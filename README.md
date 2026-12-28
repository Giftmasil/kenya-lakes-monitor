# Kenya Lakes Monitor

Tracking how Kenya's lakes have shrunk and grown since 1984, using satellite imagery and a water-segmentation model (U-Net).

> **Status:** all pipeline code is in `src/` with one Colab notebook per member in `notebooks/`. Final project due **3 January 2027**. See [`docs/final-week-tasks.md`](docs/final-week-tasks.md) for who runs what.

**Start here:** open the starter notebook in Colab, run it top to bottom, and see the lakes and satellite images for yourself:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giftmasil/kenya-lakes-monitor/blob/main/notebooks/01_explore_lakes.ipynb)

## Why this project

Many of Kenya's Rift Valley lakes (Baringo, Nakuru, Naivasha and others) have risen sharply since 2010, flooding homes, schools and roads. Others, such as Lake Ol' Bolossat, are shrinking. We measure each lake's open-water area over time and rank the lakes by how much they have changed, in either direction.

## What we're building

1. **Baseline area history (1984–2025)** for 9 Kenyan lakes, from Digital Earth Africa's Water Observations from Space (WOfS).
2. **A water-segmentation model (U-Net)** that maps water in Sentinel-2 satellite images, evaluated on lakes it never saw during training.
3. **A vulnerability ranking** of the lakes, checked against satellite water-level data.
4. **A web map** to explore the results.

## Study lakes

Baringo · Bogoria · Nakuru · Elementaita · Naivasha · Solai · Turkana · Ol Bolossat · Magadi

Their outlines are in [`data/lakes/lakes.geojson`](data/lakes/lakes.geojson). Each outline is the lake's HydroLAKES outline combined with the largest water extent satellites have seen since 1984, plus a 1 km margin. It's a **search area**, not the lake's size. See [`outputs/figures/lakes_aoi_check.png`](outputs/figures/lakes_aoi_check.png) for a picture of all nine.

## Repository layout

```
kenya-lakes-monitor/
├── .github/          # automatic PR checks + PR/issue templates
├── data/
│   ├── lakes/        # lake outlines (lakes.geojson), committed
│   ├── processed/    # small cleaned tables (CSV), committed
│   ├── raw/          # big downloaded files: NOT in git (see "Shared Google Drive")
│   └── chips/        # model training tiles: NOT in git, except manifest.csv
├── src/
│   ├── make_lakes.py # builds data/lakes/lakes.geojson
│   ├── baseline/     # yearly lake areas from WOfS / JRC
│   ├── dataset/      # Sentinel-2 export, labels, tiling, cleaning
│   ├── model/        # U-Net training, evaluation, inference
│   └── analysis/     # validation, ranking, charts
├── notebooks/        # exploration only; final code lives in src/
│   ├── 01_explore_lakes.ipynb   # starter notebook: lakes, Earth Engine, first images
│   ├── 02_wofs_areas.ipynb      # Aneselmus: baseline areas, JRC check, charts
│   ├── 03_training_data.ipynb   # Melissa: Sentinel-2 exports and chips
│   ├── 04_hand_correct.ipynb    # Melissa + Juliet: 40 hand-corrected test chips
│   ├── 05_train_model.ipynb     # Violet: train, test and map with the U-Net (GPU)
│   └── 06_results.ipynb         # Juliet: validation, ranking, figures, web map
├── app/              # web map / dashboard
├── outputs/          # figures, results (small files only)
├── report/           # written report and slides
└── docs/             # project plan, setup checklist, decisions, meeting notes
```

The full plan, with who does what and the file formats everyone must follow, is in [`docs/project-plan.md`](docs/project-plan.md).

---

## Getting started on your laptop

Requires **Python 3.11** and **Git** (or GitHub Desktop).

```bash
git clone https://github.com/Giftmasil/kenya-lakes-monitor.git
cd kenya-lakes-monitor

python -m venv .venv
# Windows:    .venv\Scripts\activate
# Mac/Linux:  source .venv/bin/activate

pip install -r requirements.txt        # everyone
pip install -r requirements-ml.txt     # only if you train or run the model
```

With GitHub Desktop instead: **File → Clone repository → Giftmasil/kenya-lakes-monitor**, then open the folder in VS Code and run the `venv` and `pip` lines in its terminal.

**Accounts:** GitHub uses your personal account. **Colab, Google Drive and Earth Engine all use your UoN student account** (`@students.uonbi.ac.ke`).

**Google Earth Engine:** the team shares one project, **`kenya-lakes-monitor`**. Ask the project lead to add your UoN email, then follow [`docs/setup.md`](docs/setup.md) to test it. On your laptop, run `earthengine authenticate` once and sign in with your UoN account. In code:

```python
import ee
ee.Initialize(project="kenya-lakes-monitor")
```

---

## Working in Google Colab

Colab's free plan is enough for this project, including the GPU for model training. **You don't need Colab Pro.**

### Why you need a setup cell

Opening a notebook from GitHub in Colab gives you **only that one notebook file**, not the rest of the repo (`src/`, `data/lakes/`…). On top of that, Colab starts on a **fresh, empty machine every session**. So every notebook that uses the repo starts with a setup cell that clones it.

### Step 1: Run this setup cell first, every session

Paste it as the **first cell** of every notebook:

```python
# ── Setup: run first in every Colab session ──────────────────────────────
import os
REPO = "/content/kenya-lakes-monitor"

if not os.path.exists(REPO):                       # first run this session: download the repo
    !git clone -q https://github.com/Giftmasil/kenya-lakes-monitor.git {REPO}
%cd {REPO}
!git pull -q                                       # get the latest version of main
!pip install -q -r requirements.txt                # install what Colab doesn't already have
# !pip install -q -r requirements-ml.txt           # uncomment only for model training
```

It takes about 30–60 seconds. After that, everything in the repo works as it does on your laptop:

```python
import geopandas as gpd
lakes = gpd.read_file("data/lakes/lakes.geojson")
lakes.explore(column="type")                       # interactive map of the 9 lakes

from src.make_lakes import LAKES                   # the team's own code imports normally
```

**Testing a teammate's branch before approving their PR:** add `!git checkout <branch-name>` after the `git pull` line.

### Step 2: Connect the shared Google Drive (when you need big data)

```python
from google.colab import drive
drive.mount("/content/drive")
DATA = "/content/drive/MyDrive/kenya-lakes"        # the team's shared data folder
```

And for Earth Engine:

```python
import ee
ee.Authenticate()                                  # pick your UoN account in the pop-up
ee.Initialize(project="kenya-lakes-monitor")
```

The first time, Colab asks you to allow access to your Drive. See **Shared Google Drive** below for what's in the folder and how to make it show up.

### Step 3: Open, edit and save notebooks

- **Open the starter notebook in one click:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giftmasil/kenya-lakes-monitor/blob/main/notebooks/01_explore_lakes.ipynb)
  (direct link: <https://colab.research.google.com/github/Giftmasil/kenya-lakes-monitor/blob/main/notebooks/01_explore_lakes.ipynb>). It already contains the setup cell, a map of the 9 lakes, the Earth Engine connection, image counts per lake, a cloud-free picture of a lake, and the MNDWI water index. **Use it as the template for your own notebooks.**
- **Open any other notebook:** in Colab, go to **File → Open notebook → GitHub**, enter `Giftmasil/kenya-lakes-monitor`, pick a branch, and choose a notebook from `notebooks/`. Or swap the file name in the link above, e.g.
  `https://colab.research.google.com/github/Giftmasil/kenya-lakes-monitor/blob/main/notebooks/<name>.ipynb`
- **Notebooks still on a branch** (not merged yet): replace `main` in the link with the branch name, or pick the branch in the **Branch** dropdown of **File → Open notebook → GitHub**.
- **Save it back to GitHub.** `main` is protected, so Colab can't save to it directly:
  1. On github.com, use the branch dropdown to create a new branch (e.g. `notebooks/explore-lakes`).
  2. In Colab: **Edit → Clear all outputs** (maps and images can push a notebook over the 5 MB limit in our checks).
  3. **File → Save a copy in GitHub**, pick **your branch**, write a commit message, and save.
  4. On github.com, open a **pull request** from that branch.
- **Never use `git push` from inside Colab.** It needs a GitHub access token, and tokens pasted into notebooks tend to get committed by accident.

### Quick shortcut: reading a single file

If a notebook only needs one file from the repo, it can skip the setup cell and read the file straight from GitHub:

```python
lakes = gpd.read_file("https://raw.githubusercontent.com/Giftmasil/kenya-lakes-monitor/main/data/lakes/lakes.geojson")
```

### Free Colab tips

- Free sessions **disconnect after a few hours or when idle**, and everything on the Colab machine is deleted. Save anything you want to keep to **Drive**.
- When training the model, **save a checkpoint to Drive after every epoch**, so a disconnect only costs one epoch.
- Only the model training needs a GPU: **Runtime → Change runtime type → T4 GPU**. Everything else runs on the normal CPU runtime.

---

## Shared Google Drive: what goes where

**Rule:** GitHub holds the **code and small results**. Google Drive holds the **big files**. Anything big can be rebuilt by a script in `src/`, so Drive is a working store, not the only copy of anything important.

| Goes in **GitHub** | Goes on **Google Drive** |
|---|---|
| All code (`src/`, `app/`) | Raw satellite downloads (`.tif`) |
| Notebooks (with outputs cleared) | Sentinel-2 composites exported from Earth Engine |
| `data/lakes/lakes.geojson` | Training chips (thousands of small `.tif` files) |
| Small CSVs (`data/processed/`, `outputs/results/`) | Model weights (`.pth`) |
| Figures (`.png`) for the report and README | Full-lake prediction maps (`.tif`) |
| Docs, report, slides | Anything over 5 MB |

Our PR checks block `.tif`, `.pth`, `.zip` and `.env` files, and anything over 5 MB, so big files can't end up in GitHub by mistake.

### Folder layout on Drive

The project lead shares one folder, `kenya-lakes`, with the whole team as **Editor**. Inside it:

```
kenya-lakes/
├── raw/
│   ├── wofs/{lake_id}/         # WOfS water maps cropped per lake (Aneselmus)
│   ├── s2/{lake_id}/           # Sentinel-2 composites from Earth Engine (Melissa)
│   └── dahiti/                 # DAHITI water-level files, {lake_id}.csv (Juliet)
├── chips/
│   ├── train/  val/  test/     # one .npz of 256×256 chips per lake-year + manifest.csv (Melissa)
│   └── test_hand/              # test_hand.npz: 40 hand-corrected test chips (Melissa + Juliet)
├── models/                     # U-Net checkpoints and best weights (Violet)
├── predictions/                # full-lake water maps for 2019 and 2025 (Violet)
└── exports/                    # temporary landing spot for Earth Engine exports
```

The subfolders mirror the repo's `data/` folder, so the same file paths work whether data is on Drive or on your laptop.

### Make the shared folder appear in Colab (each member, once)

A folder someone else shared with you **doesn't** show up under `MyDrive/` in Colab until you add a shortcut:

1. Open Google Drive → **Shared with me** → right-click `kenya-lakes`.
2. Choose **Organise → Add shortcut** (older menus say **Add shortcut to Drive**) and pick **My Drive**.
3. In Colab it's now at `/content/drive/MyDrive/kenya-lakes`.

### Earth Engine exports

`Export.image.toDrive(...)` always saves into **your own** My Drive (in a folder named by the `folder=` argument), not into the shared folder. After an export finishes, **move** the files into the right place under `kenya-lakes/` (e.g. `raw/s2/naivasha/`) so the rest of the team can see them.

### Using Drive data from scripts

Scripts should take the data location as an argument rather than hard-coding a path, so the same script runs on Colab and on laptops:

```bash
python -m src.baseline.wofs_areas --data-dir /content/drive/MyDrive/kenya-lakes   # Colab
python -m src.baseline.wofs_areas --data-dir data                                 # laptop
```

---

## How to contribute

1. Create a branch (`<task-id>/<short-name>`, e.g. `A2/lake-areas`). In GitHub Desktop: **Current branch → New branch**.
2. Work in **your own folder** under `src/` and commit as you go.
3. **Publish branch → Create Pull Request**, and fill in the template.
4. A PR can merge only when:
   - **the automatic checks pass.** They block data files, files over 5 MB, broken Python and failing tests, and check that `requirements.txt` installs.
   - **one teammate has approved it.**
5. Merge with **Squash and merge**. The branch is deleted on GitHub automatically.
6. **Start every new piece of work on a new branch.** After a merge, in GitHub Desktop: **Current branch → main → Fetch origin → Pull origin → New branch**. Don't keep committing on an old branch that's already been merged.

   Why: squash merging puts *one new commit* on `main` instead of your branch's commits. A reused branch still has its old commits, so its next PR shows them all again, sometimes with conflicts. If it's already happened, open the old branch and use **Branch → Update from main** before opening the PR.

Push at least once a week, even if the work is unfinished. New members: start with [`docs/setup.md`](docs/setup.md).

## How to run

_Filled in as each stage is built._

| Stage | Command (from the repo root) | Notebook | Owner |
|---|---|---|---|
| Lake outlines | `python -m src.make_lakes --hydrolakes <HydroLAKES_polys_v10.shp>` | — | Gift (done) |
| Baseline areas (WOfS) | `python -m src.baseline.wofs_areas` | `02_wofs_areas` | Aneselmus |
| JRC cross-check | `python -m src.baseline.jrc_areas` | `02_wofs_areas` | Aneselmus |
| Baseline charts | `python -m src.baseline.plot_areas` | `02_wofs_areas` | Aneselmus |
| Sentinel-2 exports | `python -m src.dataset.export_s2` (then `--status`) | `03_training_data` | Melissa |
| Chips + manifest | `python -m src.dataset.make_chips --data-dir <Drive folder>` | `03_training_data` | Melissa |
| Hand-corrected test set | in the notebook (`src/dataset/hand_label.py`) | `04_hand_correct` | Melissa + Juliet |
| Leave-lakes-out cross-validation | `python -m src.model.cv --chips-dir /content/chips --out-dir <Drive>/models/cv --epochs 30` | `05_train_model` | Violet |
| Train final U-Net (6 lakes) | `python -m src.model.train --chips-dir /content/chips --out-dir <Drive>/models --epochs <chosen by cv>` | `05_train_model` | Violet |
| Test vs baselines | `python -m src.model.evaluate --chips-dir /content/chips --model <Drive>/models/final_model.pth` | `05_train_model` | Violet |
| Map 2019 and 2025 | `python -m src.model.predict --data-dir <Drive folder> --model <Drive>/models/final_model.pth` | `05_train_model` | Violet |
| Trends + ranking | `python -m src.analysis.rank --dahiti-dir <Drive>/raw/dahiti` | `06_results` | Juliet |
| Figures | `python -m src.analysis.figures --dahiti-dir <Drive>/raw/dahiti` | `06_results` | Juliet |
| Web map | `python -m src.analysis.web_map` → `app/index.html` | `06_results` | Juliet |
| Tests | `pytest -q` | — | everyone |

Each script explains itself: `python -m <module> --help`.

## Team

| Name | Role |
|---|---|
| Masila Muuo Gift | Project lead & integration |
| Aneselmus Oyando | Baseline data pipeline |
| Angwenyi Melissa | Training dataset |
| Onyango Violet Atieno | Model training & evaluation |
| Otieno Juliet Jaoko | Validation, analysis & visualisation |

## Data sources

- [Digital Earth Africa: Water Observations from Space](https://www.digitalearthafrica.org/)
- [JRC Global Surface Water](https://global-surface-water.appspot.com/) (EC JRC / Google)
- [Sentinel-2](https://dataspace.copernicus.eu/) (Copernicus) and Cloud Score+ via Google Earth Engine
- [HydroLAKES](https://www.hydrosheds.org/products/hydrolakes) (lake outlines)
- [DAHITI](https://dahiti.dgfi.tum.de/) (satellite water levels)

Each data source has its own terms of use and citation requirements; see `docs/project-plan.md`.

## License

Code is released under the MIT License (see `LICENSE`).