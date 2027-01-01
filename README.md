# Kenyan Lakes Change Monitor

[![Checks](https://github.com/Giftmasil/kenya-lakes-monitor/actions/workflows/checks.yml/badge.svg)](https://github.com/Giftmasil/kenya-lakes-monitor/actions/workflows/checks.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giftmasil/kenya-lakes-monitor/blob/main/notebooks/01_explore_lakes.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Measuring how the open-water area of nine Kenyan lakes changed between 1984 and 2025, using satellite imagery and a deep-learning segmentation model, and ranking the lakes by how fast they are changing.

Several Rift Valley lakes have risen sharply since 2010, flooding homes, schools and farmland, while Lake Ol Bolossat in the central highlands is reported to be drying. This project builds one open, lake-by-lake record of those changes and states how far each result can be trusted.

University of Nairobi, AI Programming, Group 8. The full write-up is in [`report/Kenyan_Lakes_Change_Monitor_Final_Report.docx`](report/Kenyan_Lakes_Change_Monitor_Final_Report.docx).

![Change in open water between 2019 and 2025 at four lakes](outputs/figures/change_maps.png)

## Main results

- **Five lakes expanded significantly between 2010 and 2025:** Nakuru (+3.8% of its median area per year), Baringo (+3.4%, from 141 to 227 km²), Naivasha, Bogoria and Turkana. All five have high confidence, and their areas track satellite water levels closely (Spearman r = 0.86–0.98).
- **No lake shrank significantly.** Ol Bolossat's record is very noisy. The model mapped 36% less open water there in the 2025 dry season than in 2019.
- **The U-Net beat both thresholding baselines on lakes it never saw.** On 28 reviewed test tiles it reached an IoU of 0.948 and an area error of +0.9%. MNDWI > 0 reached 0.931 and +3.6%, and Otsu 0.935 and +2.8%. Most of the gain came at the salt-crusted Lake Magadi.

| Rank | Lake | Area 2010 (km²) | Area 2025 (km²) | Trend 2010–2025 (% of median per year) | Direction | Confidence |
|---|---|---|---|---|---|---|
| 1 | Nakuru | 39.6 | 68.7 | +3.84 | Expanding | High |
| 2 | Baringo | 141.1 | 227.2 | +3.38 | Expanding | High |
| 3 | Naivasha | 115.3 | 166.9 | +1.96 | Expanding | High |
| 4 | Bogoria | 34.0 | 42.6 | +1.38 | Expanding | High |
| 5 | Turkana | 7,244.9 | 8,198.6 | +0.86 | Expanding | High |
| 6 | Ol Bolossat | 7.5 | 23.0 | +1.84 | Stable | Medium |
| 7 | Solai | 7.5 | 10.9 | +1.79 | Stable | High |
| 8 | Magadi | 78.4 | 72.2 | +0.47 | Stable | High |
| 9 | Elementaita | 18.8 | 22.0 | +0.14 | Stable | High |

Source: [`outputs/results/vulnerability_ranking.csv`](outputs/results/vulnerability_ranking.csv). The interactive map of these results is [`app/index.html`](app/index.html). Download it and open it in any browser.

## How it works

![System overview](outputs/figures/pipeline.png)

1. **Long-term record (1984–2025).** Yearly open-water area of each lake from Digital Earth Africa's Water Observations from Space (WOfS), at 30 m. Years with too little clear imagery are flagged and left out of the trends. The record is checked against JRC Global Surface Water.
2. **Segmentation model (2019–2025).** A U-Net with a ResNet-34 encoder pretrained on ImageNet, fine-tuned on 10 m Sentinel-2 dry-season composites with JRC water labels. It is evaluated with leave-lakes-out cross-validation on six lakes, then tested once on three lakes it never saw (Nakuru, Magadi, Ol Bolossat), against MNDWI and Otsu thresholding.
3. **Validation and ranking.** The areas are compared with DAHITI satellite water levels and published figures. Trends are estimated with the Theil–Sen slope and tested with the Hamed–Rao modified Mann–Kendall test. The lakes are ranked, and each gets a confidence rating.

## Repository structure

```
kenya-lakes-monitor/
├── app/index.html            interactive web map of the results
├── data/
│   ├── lakes/lakes.geojson   search area of each lake
│   ├── processed/            yearly WOfS and JRC areas (CSV)
│   └── chips/manifest.csv    list of Sentinel-2 training tiles
├── docs/                     design decisions, reference values, hand-corrected labels
├── notebooks/                six Colab notebooks that run the full analysis, in order
├── outputs/
│   ├── figures/              all figures used in the report
│   ├── predictions/          2019 and 2025 areas mapped by the model
│   └── results/              cross-validation, test scores, trends and ranking (CSV)
├── report/                   final project report
├── src/
│   ├── baseline/             WOfS and JRC areas, charts
│   ├── dataset/              Sentinel-2 export, labels, tiling, hand-correction tool
│   ├── model/                U-Net training, cross-validation, evaluation, mapping
│   └── analysis/             DAHITI reader, trend tests, ranking, figures, web map
└── tests/                    automated tests (run on every pull request)
```

Large files (Sentinel-2 composites, tiles, model weights and prediction maps, about 1.1 GB) are not stored in the repository. The notebooks create them in a Google Drive folder.

## Getting started

### Requirements

- Python 3.11
- Git

### Install and test (about five minutes, no accounts needed)

```bash
git clone https://github.com/Giftmasil/kenya-lakes-monitor.git
cd kenya-lakes-monitor
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest
```

All 13 tests should pass. The result tables in `outputs/results/` and `data/processed/` and the web map in `app/` can then be used directly.

To train or run the model as well, install the extra packages (PyTorch and segmentation-models-pytorch):

```bash
pip install -r requirements-ml.txt
```

## Reproducing the full analysis

The full pipeline runs in Google Colab. Each notebook starts with a setup cell that clones this repository and installs the requirements, so it can be opened directly from GitHub: in Colab, choose **File → Open notebook → GitHub** and enter `Giftmasil/kenya-lakes-monitor`.

### Before you start

- **Google Earth Engine:** a Google account registered for Earth Engine. Replace the project ID `kenya-lakes-monitor` with your own, in `src/ee_utils.py` (`PROJECT`) and in the Earth Engine cells of the notebooks.
- **Google Drive:** a folder called `kenya-lakes` in *My Drive*, where the notebooks store large files. University Google accounts may block Drive in Colab. A personal Google account works.
- **GPU:** a GPU runtime for notebook 05 (**Runtime → Change runtime type → T4 GPU**; the free tier is enough).
- **DAHITI:** a free account at <https://dahiti.dgfi.tum.de>. Download the water-level series of the seven lakes it covers into `kenya-lakes/raw/dahiti/`, named `{lake_id}.csv` (for example `baringo.csv`).

### Run the notebooks in order

| Notebook | What it does | Main outputs | Time |
|---|---|---|---|
| `01_explore_lakes` | Shows the lake search areas and tests the Earth Engine connection | – | 2 min |
| `02_wofs_areas` | Yearly WOfS area for each lake with reliability flags, and the JRC comparison | `data/processed/wofs_areas.csv`, `jrc_areas.csv` | 5–40 min |
| `03_training_data` | Exports Sentinel-2 composites and JRC labels, cuts them into 256 × 256 tiles | tiles on Drive, `data/chips/manifest.csv` | 20–90 min |
| `04_hand_correct` | Reviews and corrects labels of the test tiles | `docs/hand_labels.json` | manual |
| `05_train_model` | Cross-validation, final model training, test evaluation, 2019 and 2025 water maps | `outputs/results/cv_*.csv`, `model_metrics.csv`, `outputs/predictions/model_areas.csv` | ~20 min (GPU) |
| `06_results` | DAHITI comparison, trend tests, ranking, figures and web map | `outputs/results/trends.csv`, `vulnerability_ranking.csv`, `outputs/figures/`, `app/index.html` | 5 min |

Each step can also be run from the command line. For example, `python -m src.analysis.rank --dahiti-dir <folder>`. Every module in `src/` explains its inputs and outputs at the top of the file.

## Data sources

All data is free and openly licensed.

| Dataset | Provider | Used for |
|---|---|---|
| [Water Observations from Space](https://www.digitalearthafrica.org/) (annual summaries, 30 m, 1984–2025) | Digital Earth Africa | Yearly lake area |
| [Global Surface Water](https://global-surface-water.appspot.com/) v1.4 (yearly and monthly history, 1984–2021) | European Commission JRC | Consistency check; training labels |
| [Sentinel-2 Level-2A, harmonised](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) (10 m, 2019–2025) | ESA Copernicus, via Google Earth Engine | Model input images |
| [Cloud Score+](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED) | Google | Cloud masking |
| [HydroLAKES v1.0](https://www.hydrosheds.org/products/hydrolakes) | Messager et al. (2016) | Starting lake outlines |
| [DAHITI](https://dahiti.dgfi.tum.de) | DGFI, Technical University of Munich | Satellite water levels for validation |

## Limitations

- WOfS and the model measure **open** water only. Shallow water under swamp vegetation, as at Ol Bolossat, is undercounted.
- The model maps the January–February dry season, while WOfS summarises the whole year.
- The Sentinel-2 maps of Lake Turkana cover only its south basin.
- DAHITI has no water-level series for Magadi or Ol Bolossat.
- The hand-corrected test set has 28 tiles, and only the Magadi tiles needed editing.

See sections 5 and 7 of the report for details.

## Team

| Name | Registration number |
|---|---|
| Masila Muuo Gift | SCS3/2109/2024 |
| Aneselmus Oyando | SCS3/2127/2024 |
| Angwenyi Melissa | SCS3/149260/2024 |
| Onyango Violet Atieno | SCS3/2137/2024 |
| Otieno Juliet Jaoko | SCS3/2111/2024 |

Lecturer: Prof. James Adunya.

This project adapts the fresh water bodies project from Topic 2.1 of *Let's Learn Artificial Intelligence: Step-Up Module* (Atal Innovation Mission, 2020) to Kenya.

## License

Code is released under the [MIT License](LICENSE). The satellite data belongs to its providers and is used under their open licences (see *Data sources*).
