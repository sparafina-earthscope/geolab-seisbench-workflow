# SeisBench GPU workflow — EarthScope GeoLab, `geolab-gpu` image

Runs a pretrained EQTransformer picking workflow (SeisBench + PyTorch) inside
an **EarthScope GeoLab** JupyterHub server launched from the
[`EarthScope/geolab-gpu`](https://github.com/EarthScope/geolab-gpu) image,
reading waveforms from the **NSF NGF EarthScope Open Data S3 bucket**.

## Target environment: `geolab-gpu`

Launched via GeoLab → Environment → **Other** (custom image), e.g.
`public.ecr.aws/earthscope-dev/geolab-gpu:0.1.0-beta` (test builds on ECR
Public; see the repo CHANGELOG for versions).

The image ships **everything this workflow needs — nothing to install**:

- **SeisBench** (PhaseNet, EQTransformer, and other pickers)
- **PyTorch 2.14** with CUDA 12.6 build (+ torchvision/torchaudio), CUDA
  toolkit and NVIDIA driver userspace (580.x by default)
- **ObsPy, DASCore, ObsPlus** — miniSEED IO
- **s3fs / boto3 / awscli** — S3 access; scratch-bucket credentials
  pre-configured on the server
- **PyOcto, GaMMA** + location tools (NonLinLoc, HypoDD, HypoInverse,
  REAL+VELEST, Pyrocko) — for the catalog step
- **dask / dask-gateway, cupy, numba-cuda** — scaling and GPU compute
- **jupyterlab-nvdashboard** — GPU utilization widget in JupyterLab

### GPU requirements (from the repo)

- The **host NVIDIA driver must match the image's driver exactly** (580.x by
  default); mismatches make CUDA packages report no GPU. See
  `geolab-gpu/README.md` if this happens.
- `torch_scatter`/`torch_sparse`/`torch_cluster` are compiled for **Tesla T4**
  (arch 7.5) by default — fine for standard GeoLab GPU hosts.
- The GPU is only used when the session runs on a **GPU host**; requesting one
  requires admin approval (help@earthscope.org / NGF Resource Request Form).

## Workflow steps (notebook)

1. **Env check** — verify seisbench/torch-CUDA/obspy/s3fs imports and GPU visibility.
2. **Model** — `sbm.EQTransformer.from_pretrained("original")` → `model.to_preferred_device(verbose=True)` (weights cached in `~/.seisbench`).
3. **Data from S3, bounded-chunk streamed** — anonymous `s3fs` on `s3://earthscope-geophysical-data`, key layout `miniseed/NETWORK/YEAR/DAYOFYEAR/STATION.NETWORK.YEAR.DAYOFYEAR`; default: CI network, 2024 DOY 359 (TA was decommissioned in 2022 — its prefix ends there). Each object is read in **32 MiB chunks** and parsed with `obspy.read()` from a `BytesIO` buffer, holding back the trailing 64 KiB (largest possible miniSEED record) so records straddling chunk boundaries are never split. **Peak kernel memory is O(chunk + one decoded chunk), not O(station-day)** — the earlier whole-object approach (1–3 GB decoded per CI station-day) exhausted the kernel and triggered cascading pod evictions. Nothing is written to disk.
4. **Sanity check** — QC excerpt only: stream one station, keep a 5-minute window, decimate, plot. Never materialize a full station-day.
5. **GPU inference** — one station at a time; within each parsed chunk, `classify(batch_size=256)` runs on **1-hour time sub-windows** so SeisBench's internal tensors stay bounded. Gaps are handled with `split()` (plain unmasked traces — `merge()` on gappy miniSEED creates masked arrays that SeisBench and ObsPy filtering reject). Integer-count channels are converted to float32. Channels too slow for the model's 1–45 Hz built-in bandpass are dropped. Picks are converted to rows from the documented `Pick` attributes (version-agnostic across seisbench 0.10.x/0.12.x — `Pick` has no `to_dict()` in either). The ObsPy warning about the 45 Hz high corner being above the 40 Hz channels' Nyquist (20 Hz) is benign — ObsPy applies a high-pass instead and picks still flow; stations with quiet days may legitimately report 0 picks at threshold 0.5 (lower the thresholds to trade precision for recall).
6. **Save** — `earthscope_picks.csv` → home drive. The per-station picks CSV is usually all that's needed downstream.
7. **QC plot** — picks overlaid on one station's waveforms.
8. **Optional training dataset** — EQTransformer characteristic functions written in SeisBench's native **HDF5 waveforms format** (home drive), ready to load into the fine-tuning workflow via `sbd.WaveformDataset(path=..., sampling_rate=100)`. It is a full re-annotation pass (the slow part) in 1-hour sub-windows with `flush_hdf5()` after each so memory stays bounded and progress is visible. Each window's P / S / detection curves are stacked into one 2-D `(3, samples)` trace with `component_order="ZNE"` / `dimension_order="CW"` — the layout the SeisBench benchmarks use (1-D per-channel arrays make `WaveformDataset` fail on a transpose). The directory stays local because h5py cannot stream to S3; copy it to `$SCRATCH_BUCKET` afterwards if you want it to persist (scratch auto-deletes after 7 days).
9. **Optional catalog** — PyOcto `associate_seisbench(picks, stations)` (ships in the image; see SeisBench notebook 03d).

## Fine-tuning workflow (transfer learning from your own picks)

`geolab_seisbench_finetune.ipynb` complements the inference notebook with a
**training example built entirely on the inference notebook's own output** —
the case that actually justifies a GeoLab GPU:

1. **Env check** — seisbench / torch-CUDA / PyOcto imports.
2. **Point at the workflow's artifacts** — `earthscope_picks.csv` (workflow
   section 6) and `bar_annotations/` (workflow section 8), with asserts and
   clear re-run instructions if either is missing.
3. **Derive training labels** — the workflow's HDF5 writer stores the
   continuous characteristic functions but no discrete pick columns, so this
   step thresholds the P/S curves with `trigger_onset` at 0.3 (the same logic
   `classify` uses) and writes a labeled copy to `train_labels/` with
   `trace_p_arrival_sample` / `trace_s_arrival_sample` columns.
4. **Pretrained model** — `sbm.PhaseNet.from_pretrained("geofon", phases="PSN", norm="std", default_args={"blinding": (200, 200)})` with `learning_rate=1e-3`, moved via `to_preferred_device()`.
5. **Data** — `sbd.WaveformDataset(path="train_labels", sampling_rate=100, cache="full")`, per-station 70/15/15 `split` column (seeded), `train_dev_test()`, `preload_waveforms()`.
6. **Augmentation** — `GenericGenerator` + `WindowAroundSample`, `RandomWindow`, `ChangeDtype`, `ProbabilisticLabeller(sigma=30)`; stream built via the `phase_dict` mapping.
7. **Training** — torch `DataLoader` (`batch_size=256`, `worker_seeding`), Adam + vector cross-entropy loss, `model.annotate_batch_pre(x, {})` per batch for inference-consistent demean/normalize; matching dev-loop for early monitoring.
8. **Evaluate + catalog** — re-stream the annotated station from S3, classify with the fine-tuned model, plot its picks against the EQTransformer picks from the CSV, then run the same PyOcto `associate_seisbench` loop as the inference notebook (preliminary locations only — no velocity model calibration).
9. **Save** — `model.save("phasenet_finetuned_on_geolab_picks")` → home drive; reload with `PhaseNet.load(...)` and swap it into the inference notebook for cheaper continuous-stream picking.

The notebook is explicit that this is **distillation-style transfer** (EQTransformer labels teaching PhaseNet on your region), not independent ground truth, and covers the from-scratch variant (`learning_rate=1e-2`), growing the training set (more stations/days in the workflow), and the full SeisBench benchmark-picker training loop (notebooks 02/03, `pick-benchmark` repo, PyTorch Lightning) for scaling up.

## GeoLab gotchas

- **60-minute inactivity auto-stop:** long GPU jobs need hourly interaction with the hub.
- **Scratch bucket expiry:** objects die 7 days after last write; copy keepers elsewhere.
- **Quotas:** compute-hours scale with server size × uptime; home drive is 50 GB — keep bulk data in `/tmp` or scratch.
- **Citation:** cite the network owners and "NSF's NGF facility operated by EarthScope".
- **Stop My Server** in the Hub Control Panel when finished — GPU hosts burn quota fast.
- **Never plot a full-day stream:** rendering ~20 station-days × 3 channels × 86,400
  samples as one matrix plot has been observed to balloon the kernel to ~13 GB and
  crash the whole GeoLab node. The QC cell plots a decimated 5-minute excerpt instead —
  keep it that way.

## Files

| File | Purpose |
|---|---|
| `geolab_seisbench_workflow.ipynb` | Inference workflow: EQTransformer picking from Open Data S3 (no installation steps needed) |
| `geolab_seisbench_finetune.ipynb` | Fine-tuning workflow: transfer learning on Iquique, PyOcto catalog loop (no installation steps needed) |