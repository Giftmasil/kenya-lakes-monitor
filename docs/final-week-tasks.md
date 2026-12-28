# Kenyan Lakes Change Monitor: final-week task guide

*Group 8 · AI Programming · Final project due 3 January 2027*

## 1. Where we are

All the code for the project is now written: the pipeline is merged (PR #8) and a second pull request (PR) adds cross-validation. That covers every script in src/, one Colab notebook per member in notebooks/, and tests that run automatically on every PR. The yearly lake areas from WOfS (data/processed/wofs_areas.csv) have also been computed once already, so Juliet can start on the ranking straight away.

What is left cannot be done by code alone: running the notebooks under your own UoN accounts (Earth Engine, Drive, Colab GPU), checking 40 test chips by eye, downloading DAHITI water levels, approving each other's PRs, checking the results make sense, and writing the report. This guide says exactly who does what, in which order, and what counts as done.

The model is not built from scratch. We fine-tune a U-Net whose ResNet-34 encoder was already trained on ImageNet, using the segmentation-models-pytorch library (transfer learning). Our own work is the data pipeline, the training loop, the baselines, the testing and the analysis around it. Every script starts with a plain-English explanation of what it does; read the ones for your part so you can explain them.

![How the parts fit together. Component 1 is Aneselmus, Component 2 is Melissa (data) and Violet (model), Component 3 is Juliet, and Gift joins everything.](../outputs/figures/pipeline.png)

*How the parts fit together. Component 1 is Aneselmus, Component 2 is Melissa (data) and Violet (model), Component 3 is Juliet, and Gift joins everything.*

## 2. Timeline

| When | What | Who |
|---|---|---|
| Sun 27–Mon 28 Dec | Merge the code PRs (pipeline, then cross-validation). Everyone finishes the setup checklist (Earth Engine test). Juliet registers on DAHITI. | Gift (PR), one reviewer, everyone |
| Mon 28 Dec | Sentinel-2 exports and chips. Check the WOfS areas, run the JRC check and charts. Download DAHITI levels; first ranking run. | Melissa, Aneselmus, Juliet |
| Tue 29 Dec | Cross-validate the U-Net (3 rounds) and train the final model. Hand-correct the 40 test chips. | Violet; Melissa + Juliet |
| Wed 30 Dec | Test the model (with the hand-corrected set) and map 2019 and 2025. Final ranking, figures and web map. | Violet; Juliet |
| Thu 31 Dec | All result PRs merged. Every member sends Gift their report section. | Everyone |
| 1–3 Jan | Code freeze. Gift assembles the report and does the final reproducibility check. Submit on 3 January. | Gift, everyone reviews |

If someone is stuck for more than a few hours, post the exact error message in the group chat. Most problems are an account mix-up (personal Gmail instead of the UoN account) or a missing Drive shortcut.

## 3. How to put your results into GitHub

Every notebook ends with a cell that downloads your results as a zip file. Upload them through the GitHub website, so nobody needs a token in Colab:

1. On github.com/Giftmasil/kenya-lakes-monitor, open the branch dropdown (it says main), type a new branch name such as A/baseline-results, and click Create branch.
2. Still on your branch, open the folder the file belongs in (for example data/processed), click Add file → Upload files, drag the file in, and commit to your branch.
3. Click Compare & pull request, fill in the template, and ask one teammate to review.
4. When the checks are green and one person has approved, click Squash and merge.

Large files (GeoTIFFs, .npz chips, model weights) never go to GitHub; the automatic checks block them. They stay in the shared Drive folder kenya-lakes. Review rule for this week: approve a PR once you've opened the files and they look sensible; reply within a few hours.

## 4. Tasks by member

### 4.1 Masila Muuo Gift (project lead and integrator)

**Tonight**

1. Pipeline code: already merged (PR #8). Cross-validation update: unzip kenya-lakes-cv-update.zip into your local kenya-lakes-monitor folder, replacing files when asked. In GitHub Desktop: Fetch origin and switch to main first, then Current branch → New branch → G/cross-validation, commit everything, Publish branch, Create Pull Request.
2. Ask Violet (or anyone) to approve. Merge with Squash and merge. Violet cannot run notebook 05 until this is merged.
3. Check in Google Cloud (IAM for project kenya-lakes-monitor) that Aneselmus, Melissa and Juliet are added with Service Usage Consumer and Earth Engine Resource Writer, and that all four can open the shared Drive folder as Editor.
4. Post in the group chat: the PR is merged, the link to this guide, and the deadline for each person's part.

**During the week**

- Review and merge PRs quickly. After each merge, open the next notebook in the chain once to check it still runs (integration check, task G5).
- Keep docs/meetings.md short: one entry per day this week with who finished what and any blocker. Add any new decision to docs/decisions.md.
- Write the report sections that are yours: Abstract, Introduction and problem, Study area and data, Discussion (edit), Conclusion. Reuse the proposal text; it already has verified sources.

**1–3 January**

- Collect every section and make the report one voice; every figure needs a caption and every number a source or a file it comes from.
- Final reproducibility test (G8): open each notebook from the README in a fresh Colab session and check it runs from top to bottom without errors.
- Update the README status line, make sure app/index.html opens, and submit on 3 January.

> Done when: code PR merged tonight, every member's PR merged by 31 Dec, report submitted on 3 Jan.

### 4.2 Aneselmus Oyando (baseline record)

Notebook: notebooks/02_wofs_areas.ipynb (CPU runtime). Tasks A1–A5.

1. Finish your row in docs/setup.md (Earth Engine test) if you haven't. You need Earth Engine for step 3.
2. Run the setup cell and the WOfS cell. data/processed/wofs_areas.csv is already in the repo, so the cell reuses it in seconds. To check the numbers yourself, change the cell to !python -m src.baseline.wofs_areas --overwrite --lakes baringo nakuru and compare (Turkana alone takes a long time, so don't rerun it unless needed).
3. Do the sanity checks written in the notebook: Baringo near 118 km² in 1995 (we get 119.3) and up about 60–65% from 2010 to 2025 (we get 61%); compare each lake with docs/reference_values.csv. Note any lake that looks wrong.
4. Run the JRC cross-check (needs Earth Engine, a few minutes) and the charts cell.
5. Download the zip and upload data/processed/jrc_areas.csv and outputs/figures/wofs_areas_all_lakes.png on a branch (and wofs_areas.csv if you recomputed it). Open a PR.
6. Write your report section: Baseline area method (about 1 page). Explain the 4 steps in src/baseline/wofs_areas.py, the reliability rule, why unreliable years are blank and not zero, and what the JRC comparison showed.

**What your code does (so you can explain it)**

For each lake and year, wofs_areas.py downloads Digital Earth Africa's WOfS annual summary inside the lake outline. A 30 m pixel is water if it was wet in at least half of that year's clear satellite looks. Only water connected to the lake's main body counts (the main body is water in at least half of all looks since 1984), which removes nearby ponds and rivers. Area is the pixel count × 900 m² because the grid is equal-area. A year is unreliable when more than 5% of the lake had no clear look or the median pixel had fewer than 3. jrc_areas.py asks Earth Engine for JRC Global Surface Water's yearly water class inside the same outline, as an independent check.

> Done when: jrc_areas.csv and the chart are merged (by 29 Dec) and your report section is with Gift (by 31 Dec).

### 4.3 Angwenyi Melissa (training data)

Notebooks: notebooks/03_training_data.ipynb, then 04_hand_correct.ipynb with Juliet (CPU runtime). Tasks M1–M7.

1. Finish your row in docs/setup.md and add the kenya-lakes shortcut to your My Drive (docs/setup.md, step 3). Both are needed.
2. Mon 28 Dec, early: run notebook 03 up to Start the exports, once only. It starts 36 Earth Engine export tasks (9 lakes × 2019, 2020, 2021, 2025).
3. Re-run the status cell until all say COMPLETED (usually 20–90 minutes). If one fails, restart just that one as the notebook shows.
4. Run the move cell (copies the exports into kenya-lakes/raw/s2/), look at one composite, then run Make the chips. Tell Violet in the chat when chips are ready, with the chip counts per lake.
5. Upload data/chips/manifest.csv on a branch and open a PR.
6. Tue 29 Dec: hand-correct chips 0–19 in notebook 04 (Juliet does 20–39). Then combine both sets of fixes into one docs/hand_labels.json, run hl.build(...) once, and upload hand_labels.json in a PR.
7. Write your report section: Training dataset and cleaning (about 1 page): composites and Cloud Score+, JRC labels and the 255 'ignore' value, the chip cleaning rules, the split by lake and why, and how the 40 chips were corrected.

**What your code does**

export_s2.py builds a cloud-free median of all Sentinel-2 images taken in January and February (a dry season) for each lake, keeping only pixels Cloud Score+ rates at least 0.60 clear, and adds a water label from the JRC monthly history (1 water, 0 land, 255 never observed). make_chips.py cuts each image into 256 × 256 pixel chips (2.56 km), drops chips that are mostly no-data, keeps every shoreline chip but only a quarter of the all-land or all-water chips in the training lakes, and saves one compressed file per lake and year. The split is by lake, so the model is always tested on lakes it has never seen.

> Done when: chips on Drive and manifest merged (28 Dec), hand_labels.json merged and test_hand.npz built (29 Dec), report section with Gift (31 Dec).

### 4.4 Onyango Violet Atieno (model)

Notebook: notebooks/05_train_model.ipynb. Runtime → Change runtime type → T4 GPU. Tasks V1–V6. Starts once Melissa says the chips are ready, and after the review-fixes PR (cross-validation code) is merged.

1. Run the GPU check, setup and Drive cells, then copy the chips to the Colab machine.
2. Run the cross-validation cell: 3 rounds, each training on 4 development lakes and testing on the 2 it left out (about 10–25 minutes a round). If Colab disconnects, reconnect, re-run the setup cells and this cell: each round resumes from its last saved epoch.
3. Read the per-lake table and cv_curve.png. Note any lake far below the others and what is different about it. If the mean U-Net IoU is below about 0.5, tell Gift before going on.
4. Train the final model on all 6 development lakes; the notebook passes it the number of epochs the cross-validation chose.
5. Run the final test once the hand-corrected set is built (Melissa and Juliet). The test_hand rows decide success; the JRC rows are for comparison. Do the error analysis: which method wins on each test lake, and where does the U-Net fail?
6. Run Map all nine lakes in 2019 and 2025. Upload the results zip (cross-validation files, model_metrics.csv, the figures and outputs/predictions/model_areas.csv) in a PR by 30 Dec, then tell Juliet so she can rerun the ranking.
7. Write your report section: Model and evaluation (1–1.5 pages): transfer learning, the cross-validation table (every lake, plus mean ± spread), the final test against both baselines, the error analysis, and the 2019 vs 2025 areas.

**What your code does**

cv.py runs leave-lakes-out cross-validation on the six development lakes: three rounds, each holding out two lakes, so every development lake gets a score from a model that never saw it, plus a mean and spread. It also picks the number of training epochs that works best on unseen lakes. train.py then fine-tunes the final U-Net (a ResNet-34 encoder pretrained on ImageNet, first layer changed to take our 6 bands) on all six lakes for that many epochs, with Dice loss plus binary cross-entropy and pixels labelled 255 ignored. evaluate.py tests that model once on the three lakes never used before, against MNDWI > 0 and MNDWI with one Otsu threshold per lake. predict.py slides the model across each whole lake with overlapping windows, keeps water inside the outline, removes patches smaller than 0.5 km² and reports the area. Turkana is mapped for its south basin only.

> Done when: cross-validation and final model done (29 Dec), results PR merged (30 Dec) and report section with Gift (31 Dec).

### 4.5 Otieno Juliet Jaoko (validation, ranking and web map)

Notebooks: 04_hand_correct.ipynb (chips 20–39, with Melissa), then 06_results.ipynb (CPU runtime). Tasks J2–J7.

1. Tonight: finish your row in docs/setup.md and register at dahiti.dgfi.tum.de (approval can take a little while).
2. Mon 28 Dec: for every study lake DAHITI covers, download the water-level time series and save it on the shared Drive as kenya-lakes/raw/dahiti/{lake_id}.csv (baringo.csv, turkana.csv, and so on). Run the first cells of notebook 06 to check the files read correctly.
3. Run the ranking, figures and web map cells for a first version. It works with only wofs_areas.csv; the JRC and model checks are added automatically when those files are merged.
4. Tue 29 Dec: hand-correct chips 20–39 in notebook 04 and send your fixes to Melissa.
5. Wed 30 Dec, after Aneselmus's and Violet's PRs are merged: rerun notebook 06 for the final ranking. Check it makes sense: the Rift lakes should be expanding since 2010 and Ol Bolossat should not be high confidence. Upload the results zip in a PR.
6. Write your report sections: Validation and vulnerability ranking (1–1.5 pages) and Limitations (half a page), using ranking.png, validation.png and the map.

**What your code does**

rank.py uses only reliable years. For each lake it fits a Theil–Sen trend (the median of the slopes between every pair of years, so one odd year barely moves it) and runs a Mann–Kendall test to see whether the trend is real (p < 0.05), for 1984–2025 and for 2010–2025. A lake is expanding or shrinking if its 2010–2025 trend is significant, otherwise stable. It checks that JRC shows the same direction, measures how well area and DAHITI water level move together (Spearman r), compares the model's 2025 area with WOfS, gives each lake a high, medium or low confidence rating, and ranks lakes by trend as a % of their median area per year. figures.py and web_map.py turn the results into the report charts and a self-contained HTML map.

> Done when: DAHITI files on Drive (28 Dec), hand fixes sent (29 Dec), final results PR merged (30 Dec), report sections with Gift (31 Dec).

## 5. The final report

Gift compiles the report from everyone's sections. Keep the same voice as the proposal (formal, "we", no inflated words) and give a source or a results file for every number.

| Section | Main content | Writer |
|---|---|---|
| Abstract | Problem, method, main results in about 200 words | Gift |
| 1. Introduction and problem | From the proposal, updated | Gift |
| 2. Study area and data | Lakes table, data sources, outline method | Gift + Aneselmus |
| 3. Baseline area method and results | WOfS method, reliability, JRC check, chart | Aneselmus |
| 4. Training dataset | Composites, labels, chips, split, hand-corrected set | Melissa |
| 5. Model and evaluation | Transfer learning, cross-validation per lake, final test vs baselines, error analysis, maps | Violet |
| 6. Validation and ranking | DAHITI and JRC checks, trends, ranking table, map | Juliet |
| 7. Discussion and limitations | What worked, what didn't (Ol Bolossat, Turkana subset, labels) | Juliet, Gift edits |
| 8. Conclusion | Answer the three research questions directly | Gift |
| References and appendix | Reference list; table of who did what | Gift |

## 6. Final checklist (by 3 January)

- data/processed/wofs_areas.csv and jrc_areas.csv merged, with the baseline chart.
- data/chips/manifest.csv and docs/hand_labels.json merged; chips, test_hand.npz and model weights on the shared Drive.
- outputs/results/cv_metrics.csv, model_metrics.csv and outputs/predictions/model_areas.csv merged, with the cross-validation, example and training figures.
- outputs/results/vulnerability_ranking.csv and trends.csv merged, with ranking, validation and model comparison figures.
- app/index.html opens and shows all nine lakes.
- Every notebook runs top to bottom in a fresh Colab session; README status line updated; tests green on main.
- Report complete, every member's section in, submitted on 3 January.
