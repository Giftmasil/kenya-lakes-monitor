"""Export Sentinel-2 composites (and JRC water labels) for every lake to Google Drive.

Tasks M1, M2 and M6 (Melissa). One GeoTIFF per lake and year, 10 m, EPSG:32637 (UTM 37N):

    {lake_id}_{year}.tif
      bands 1-6 : B2 B3 B4 B8 B11 B12, surface reflectance x 10000 (UINT16, 0 = no data)
      band 7    : label (training years only): 0 land, 1 water, 255 unknown

Years: 2019, 2020 and 2021 with labels (JRC monthly labels stop in 2021), and 2025
without a label (used only for the model's 2025 map). 2019 doubles as the first map year.

Earth Engine saves exports into YOUR OWN Google Drive, in a folder called
`kenya-lakes-exports`. When the tasks finish, move the files into the shared folder
`kenya-lakes/raw/s2/` (the Colab notebook 03_training_data.ipynb does this for you).

Turkana is too big to export at 10 m, so only its south basin is used (see common.py).

Run (needs Earth Engine access; starts 36 export tasks, which take 20-90 minutes):
    python -m src.dataset.export_s2            # start the exports
    python -m src.dataset.export_s2 --status   # see which tasks have finished
"""
from __future__ import annotations

import argparse

import ee

from src.common import EXPORT_CRS, MAP_YEARS, TRAIN_YEARS, lake_region, load_lakes
from src.ee_utils import init, jrc_label, s2_composite, to_ee

FOLDER = "kenya-lakes-exports"


def start_exports(lake_ids=None, years=None):
    lakes = load_lakes()
    if lake_ids:
        lakes = lakes[lakes.lake_id.isin(lake_ids)]
    years = years or sorted(set(TRAIN_YEARS) | set(MAP_YEARS))
    for _, lake in lakes.iterrows():
        region = to_ee(lake_region(lake))
        for year in years:
            img = s2_composite(region, year)
            if year in TRAIN_YEARS:
                img = img.addBands(jrc_label(year))
            task = ee.batch.Export.image.toDrive(
                image=img.clip(region),
                description=f"{lake.lake_id}_{year}",
                folder=FOLDER,
                fileNamePrefix=f"{lake.lake_id}_{year}",
                region=region.bounds(),
                scale=10,
                crs=EXPORT_CRS,
                maxPixels=1e11,
                fileFormat="GeoTIFF",
            )
            task.start()
            print(f"started export {lake.lake_id}_{year}")
    print(f"\nTrack progress with --status or at https://code.earthengine.google.com/tasks")


def show_status():
    tasks = [t for t in ee.batch.Task.list() if t.config.get("description", "").split("_")[-1].isdigit()]
    for t in sorted(tasks, key=lambda t: t.config["description"]):
        s = t.status()
        print(f"{s['description']:<22} {s['state']:<10} {s.get('error_message', '')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lakes", nargs="*", help="lake_ids (default: all 9)")
    ap.add_argument("--years", nargs="*", type=int, help="years (default: 2019 2020 2021 2025)")
    ap.add_argument("--status", action="store_true", help="only list export tasks and their state")
    args = ap.parse_args()
    init()
    if args.status:
        show_status()
    else:
        start_exports(args.lakes, args.years)


if __name__ == "__main__":
    main()
