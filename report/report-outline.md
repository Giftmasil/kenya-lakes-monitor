# Final report outline

Gift assembles the report from these sections. Send your section to Gift by **31 December**.
Same voice as the proposal: formal, "we", short sentences, a source or a results file for every number.

| # | Section | Main content | Writer | Length |
|---|---|---|---|---|
| – | Abstract | Problem, method, main results | Gift | ~200 words |
| 1 | Introduction and problem | From the proposal, updated with our results | Gift | 1–1.5 pages |
| 2 | Study area and data | Lakes table, data sources, how the outlines were built | Gift + Aneselmus | 1 page |
| 3 | Baseline record | WOfS method, reliability rule, JRC check, `wofs_areas_all_lakes.png` | Aneselmus | 1 page |
| 4 | Training dataset | Composites, Cloud Score+, JRC labels, chips, split by lake, 40 hand-corrected chips | Melissa | 1 page |
| 5 | Model and evaluation | Transfer learning (pretrained ResNet-34 U-Net), leave-lakes-out cross-validation (`cv_metrics.csv`, `cv_curve.png`), final test vs MNDWI and Otsu, error analysis, 2019 vs 2025 maps | Violet | 1–1.5 pages |
| 6 | Validation and ranking | DAHITI and JRC checks, trend tests, `vulnerability_ranking.csv` as a table, `ranking.png`, web map screenshot | Juliet | 1–1.5 pages |
| 7 | Discussion and limitations | What worked; Ol Bolossat (swamp), Turkana south basin only, label errors, cloud gaps | Juliet (Gift edits) | 1 page |
| 8 | Conclusion | Direct answers to RQ1, RQ2, RQ3 from the proposal | Gift | ½ page |
| – | References | APA, same style as the proposal | Gift | – |
| – | Appendix | Table of who did what; link to the repo and web map | Gift | – |

Results files to use:

- `data/processed/wofs_areas.csv`, `data/processed/jrc_areas.csv`
- `outputs/results/cv_metrics.csv`, `outputs/results/model_metrics.csv`, `outputs/predictions/model_areas.csv`
- `outputs/results/trends.csv`, `outputs/results/vulnerability_ranking.csv`
- `outputs/figures/*.png`, `app/index.html`
