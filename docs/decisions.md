# Decisions log

Every project decision, with its date and reason. Add new ones at the bottom.

| Date | Decision | Reason | Decided by |
|---|---|---|---|
| 2026-11-26 | Project: Kenyan lakes change monitor (not breast cancer detection) | Real, messy data; locally relevant; results can be checked against published studies | Group |
| 2026-11-26 | Study lakes: Baringo, Bogoria, Nakuru, Elementaita, Naivasha, Solai, Turkana, Ol Bolossat, Magadi | Mix of growing, shrinking, dam-affected and hard (soda/swamp) lakes; Lake Victoria out of scope | Group |
| 2026-11-26 | "Vulnerable" = largest change in either direction | Many Kenyan lakes are rising and flooding, not only shrinking | Group |
| 2026-11-26 | Baseline areas from Digital Earth Africa WOfS | Ready-made water maps for Africa, 1984–2025, free | Group |
| 2026-11-26 | Model: U-Net (PyTorch), not TensorFlow Object Detection API | The API in the book is deprecated; bounding boxes give poor area estimates | Group |
| 2026-11-26 | Dependencies via pip `requirements.txt` (not conda) | Works the same on Windows laptops and Colab | Gift |
| 2026-11-26 | Repo is public; all changes to `main` go through reviewed PRs | Free-plan branch protection only works on public repos | Gift |
| 2026-11-26 | Lake outlines = HydroLAKES ∪ WOfS all-time water (≥5%), holes filled, +1 km buffer | HydroLAKES outlines are older than the post-2010 lake rise; WOfS adds the newly flooded area | Gift |
| 2026-11-26 | Lake `type` values are freshwater / saline / swamp | Turkana is saline-alkaline but not a soda lake, so one "saline" class is more accurate | Gift || 2026-12-27 | Model map years are 2019 and 2025 (not 2016) | Earth Engine's Sentinel-2 Level-2A collection does not have global coverage for 2017–2018, so 2019 is the first reliable year over Kenya | Gift |
| 2026-12-27 | Training labels from JRC monthly history for Jan–Feb 2019, 2020, 2021 | JRC monthly data ends in 2021; same dry-season months as the composites | Gift |
| 2026-12-27 | Chips stored as one .npz per lake-year instead of one GeoTIFF per chip (contract C3 updated) | Google Drive is very slow with thousands of small files; one file per lake-year loads in seconds | Gift |
| 2026-12-27 | Turkana: model uses only its south basin (36.35–36.75°E, 2.35–2.75°N); WOfS record reads Turkana at 90 m | Whole lake at 10 m is too big to export; at 90 m the WOfS area changes by far less than 1% for a ~7,000 km² lake | Gift |
| 2026-12-27 | WOfS "main body" = water in ≥50% of all clear looks since 1984 (all-time summary); a year's area keeps only water connected to it | Works for lakes whose centre is sometimes dry (Magadi, Ol Bolossat), unlike a fixed centre point | Gift |
| 2026-12-27 | Model maps drop water patches < 0.5 km² inside the outline | Removes ponds and speckle noise; lakes are all much larger | Gift |
| 2026-12-27 | Direction of change uses 2010–2025 (Mann–Kendall p < 0.05); ranking by the absolute Theil–Sen slope as % of median area per year | The post-2010 rise is the question; % makes small and large lakes comparable | Gift |
| 2026-12-28 | Trend significance uses the Hamed–Rao modified Mann–Kendall test | Yearly lake areas are autocorrelated; the plain test overstates significance | Gift |
| 2026-12-28 | Confidence uses the share of reliable years in 2000–2025 | Landsat coverage of East Africa in 1985–1999 is poor for every lake, so it says nothing about a particular lake | Gift |
| 2026-12-28 | Otsu baseline threshold is set once per lake, not per chip | Otsu needs both land and water in the histogram; all-water or all-land chips give meaningless thresholds | Gift |
| 2026-12-28 | Training seed fixed at 42 | So a rerun gives the same model | Gift |
| 2026-12-28 | Leave-lakes-out cross-validation (3 folds of 2 lakes) on the 6 development lakes; final model trained on all 6; Nakuru, Magadi and Ol Bolossat kept as an untouched final test | A single fixed split gives one score that depends on which lakes were held out; rotating gives a per-lake score and a spread, while the untouched test lakes keep the headline result honest. Raised by Violet | Group |
| 2026-12-28 | Number of training epochs chosen from the mean held-out IoU across the cross-validation folds | Replaces early stopping on Bogoria and Solai, which are now part of the rotation. This makes the cross-validation scores slightly optimistic, which is why the final test lakes stay separate | Gift |
