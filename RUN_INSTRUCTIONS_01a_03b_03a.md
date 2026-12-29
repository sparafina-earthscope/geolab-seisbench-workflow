# Running the EarthScope SeisBench workflow on GeoLab: 01a → 03b → 03a → 03c

Step-by-step instructions for running the adapted SeisBench tutorials
**01a (dataset basics) → 03b (creating a dataset) → 03a (training PhaseNet)
→ 03c (using the trained model)** on the EarthScope JupyterHub (**GeoLab**),
using waveforms from the
**NSF NGF EarthScope AWS Open Data bucket** (`s3://earthscope-geophysical-data`).

All three notebooks are self-contained and verified end-to-end (0 errors).
They run **anonymously** — no AWS credentials and no EarthScope account are
needed. Each notebook installs SeisBench itself if it is missing.

Waveforms are **streamed directly from the public HTTPS endpoint of the
bucket** (`https://earthscope-geophysical-data.s3.us-east-2.amazonaws.com/...`)
with plain `urllib` — no `s3fs`, no `fsspec`, no asyncio, and no raw
miniSEED files kept on disk. Each station-day object (~15–40 MB) is fetched
into memory and parsed by ObsPy in one step.

---

## 0. Prerequisites

- An EarthScope CUG account and access to GeoLab: https://geolab.earthscope.org
- ~1 GB of free disk in the session (waveform streams are ~15–40 MB each and
  are held in memory, not saved to disk)
- No GPU required — all three notebooks run on CPU (a GPU host, e.g. the
  `geolab-gpu` image, just makes 03a faster).

## 1. Launch a GeoLab session

1. Log in at **https://geolab.earthscope.org**.
2. Choose (or create) a server. The default CPU image is fine; SeisBench,
   PyTorch and ObsPy are all preinstalled there (and the notebooks handle
   installation themselves if anything is missing).
3. Click **Start** and wait for JupyterLab to open.

## 2. Get the notebooks

**Option A — clone the repo** (recommended, keeps everything together):

```bash
git clone https://github.com/<your-fork-or-repo>/geolab-seisbench-workflow.git
cd geolab-seisbench-workflow
```

**Option B — upload manually:** in JupyterLab, drag the three notebooks
(`01a_dataset_basics_earthscope.ipynb`, `03b_creating_a_dataset_earthscope.ipynb`,
`03a_training_phasenet_earthscope.ipynb`) into the file browser.

> If you run the notebooks from the repo root, the downloaded data and
> outputs are written next to the notebook. Running them inside the cloned
> folder is the simplest setup.

## 3. Run 01a — Dataset basics

**Notebook:** `01a_dataset_basics_earthscope.ipynb`
**Runtime:** ~2–5 minutes

What it does:
1. Streams a broadband station-day (miniseed, anonymous HTTPS access) from
   the EarthScope bucket into memory.
2. Reads the inventory from the EarthScope FDSN station service and removes
   the instrument response (restitution to velocity).
3. Builds a single-component SeisBench `WaveformDataset` and shows how to
   load, filter and slice it.

Steps:
1. Open the notebook and select the kernel.
2. **Run → Run All Cells**.
3. Expected result: all cells execute without errors; you end with a loaded
   `WaveformDataset`, a waveform plot, and a small dataset directory written
   to disk (e.g. `./earthscope_demo_data/seisbench_dataset/`).

## 4. Run 03b — Creating a dataset

**Notebook:** `03b_creating_a_dataset_earthscope.ipynb`
**Runtime:** ~5–15 minutes (the STA/LTA detection pass dominates)

What it does:
1. Queries the **USGS event catalog** for a region and time window.
2. Streams the corresponding station-day waveforms from the EarthScope
   bucket and restitutes them.
3. Runs **STA/LTA detection + picking** to label events.
4. Writes a SeisBench **event dataset** (~138 examples in the verified run,
   split 41/31/66 train/dev/test) and shows how to load it.

Steps:
1. Open the notebook.
2. **Run → Run All Cells**.
3. Expected result: 0 errors; a catalog-derived `WaveformDataset` is written
   (e.g. `./earthscope_event_dataset/`) and its metadata/split are printed.

> Note: 03b does **not** read 01a's output — it is independent. You can run
> them in either order, but 01a first gives you the basic dataset vocabulary
> that 03b then extends.

## 5. Run 03a — Training PhaseNet

**Notebook:** `03a_training_phasenet_earthscope.ipynb`
**Runtime:** ~5–10 minutes on CPU (minutes to ~1–2 h on a GPU host, depending
on epochs/hardware)

What it does:
1. Streams PFO + TAU station-days (BH1/BH2/BHZ, 40 Hz) from the bucket.
2. Restitutes to velocity using the EarthScope FDSN station service.
3. Builds a small **training dataset** around a real M≈3.6 event
   (2024-05-31, US1000TCVNZ) labeled with the pretrained PhaseNet's picks.
4. Trains a **freshly initialized PhaseNet** from scratch with the standard
   SeisBench generator pipeline (5 epochs), then evaluates it on the dev set
   and on the raw waveform stream, and saves the model.

Steps:
1. Open the notebook.
2. **Run → Run All Cells**.
3. Expected result: 0 errors; training loss decreases over epochs; plots of
   training samples, dev-set predictions, and model annotations are shown;
   the trained model is saved to `./my_phasenet_model`.

> The demo dataset is deliberately tiny (1–2 traces), so the train/dev split
> falls back to a copy with a printed note. For a realistic training
> campaign, scale up the dataset in 03b (more events/stations) and point
> 03a's data cell at that dataset.

## 5b. Run 03c — Using the trained model

**Notebook:** `03c_using_a_trained_model_earthscope.ipynb`
**Runtime:** ~3–6 minutes on CPU
**Prerequisite:** 03a must have been run in the same folder (it writes the
saved model to `./my_phasenet_model`).

What it does:
1. **Loads** the trained PhaseNet back from disk (`sbm.PhaseNet.load`).
2. **Streams fresh data** from a station 03a did not use (SUR) — genuinely
   out-of-sample data.
3. **Applies the loaded model** with the async bridge
   (`await model.annotate_async(...)`) and plots the P/S probability curves.
4. **Cross-checks** against the USGS catalog whether any nearby event
   occurred that day (on this demo day: none — and the model correctly
   finds nothing to pick).

Steps:
1. Open the notebook (same folder as 03a's run).
2. **Run → Run All Cells**.
3. Expected result: 0 errors; the model architecture prints on load, the
   annotation plot renders, and the catalog cross-check reports the day's
   (lack of) nearby seismicity.

> The demo model is trained on 1–2 traces, so finding nothing on a fresh day
> is the expected, honest outcome — the notebook demonstrates the
> load → stream → apply pattern, not picker accuracy.

## 6. Outputs & artifacts

| Notebook | Writes | Notes |
|---|---|---|
| 01a | `./earthscope_demo_data/seisbench_dataset/` (metadata.csv + waveforms.hdf5) | small single-component dataset |
| 03b | `./earthscope_event_dataset/` | catalog-derived event dataset with train/dev/test split |
| 03a | `./train_data/`, `./my_phasenet_model` | labeled windows, trained model (waveforms are streamed, not saved) |
| 03c | — (reads only) | applies the model from 03a; writes nothing |

- **GeoLab home drive is limited (50 GB)** — keep bulk data in `/tmp` or the
  scratch bucket; copy keepers (like a trained model) to the home drive.
- **60-minute inactivity auto-stop:** if a training run takes longer, keep
  the hub tab active or checkpoint your work.
- Re-running a notebook re-streams the waveforms from the bucket; each run
  is fully self-contained (nothing is cached on disk).

## 7. Citation

If you use these notebooks, cite the network operators and:
"NSF's NGF facility operated by EarthScope" — plus the SeisBench paper
(Woollam et al., 2022, Seismological Research Letters).

---

## Troubleshooting

- **`ModuleNotFoundError: seisbench`** — run the first cell; it installs
  SeisBench automatically (or `pip install seisbench` in a terminal).
- **Kernel corruption / hang (`RuntimeError: cannot enter context ... is
  already entered`, `Task was destroyed but it is pending!`, or a cell that
  never finishes)** — this is a known incompatibility between SeisBench's
  *synchronous* model API and `ipykernel >= 7` (GeoLab ships ipykernel 7 on
  Python 3.12). SeisBench calls `nest_asyncio.apply()` at import time and its
  sync `classify()`/`annotate()` then run `asyncio.run()` on the kernel's
  already-running event loop. On ipykernel >= 7 this corrupts the kernel
  process-globally: context-entry errors and pending-task spam, and cells
  after the model call can hang or never complete. **These notebooks avoid
  the bug entirely** by using SeisBench's async bridge —
  `await model.classify_async(...)` / `await model.annotate_async(...)` —
  which runs on the kernel's own event loop and is the verified-clean path.
  If you port these notebooks back to SeisBench's sync API on GeoLab (or hit
  the same failure elsewhere), convert the calls to the async variants
  instead of patching the environment; no GeoLab package changes are
  required. See the upstream reports at
  https://github.com/UKGovernmentBEIS/inspect_ai/issues/4530 for the
  upstream report on the same ipykernel-7 / nest_asyncio incompatibility.
  Each notebook's *Environment diagnostic* cell reports the ipykernel
  version. If a run ever gets wedged,
  **Kernel → Restart Kernel & Clear Outputs** and re-run from the top — each
  run is self-contained.
- **Slow/noisy stream fetch** — the bucket is in `us-east-2`; GeoLab sessions
  in AWS fetch it at full speed. Retrying the cell is safe (each cell streams
  everything it needs from scratch).
- **FDSN station service timeout** — the EarthScope station service can be
  briefly unavailable; re-run the cell.
- **Out-of-memory on a big dataset** — reduce the number of stations/events
  in the config cell at the top of the notebook.