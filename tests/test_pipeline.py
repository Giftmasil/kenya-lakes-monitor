"""Small tests for the pure-Python parts of the pipeline (run automatically on every PR).

They use made-up arrays, so they need no internet, no Earth Engine and no PyTorch.
Run locally with:  pytest -q
"""
import numpy as np
import pandas as pd

from src.analysis.dahiti import read_dahiti, yearly_levels
from src.analysis.rank import analyse, confidence, direction, value_near
from src.common import IGNORE, drop_small_blobs, keep_connected, mndwi
from src.dataset.hand_label import apply_fix
from src.dataset.make_chips import chip_stats, select_chips, tile_array
from src.model.metrics import confusion, mndwi_otsu, mndwi_zero, scores


def test_keep_connected_drops_separate_pond():
    water = np.zeros((10, 10), bool)
    water[1:4, 1:4] = True          # lake
    water[7:9, 7:9] = True          # pond, not touching the lake
    core = np.zeros_like(water)
    core[2, 2] = True
    out = keep_connected(water, core)
    assert out[1:4, 1:4].all() and not out[7:9, 7:9].any()


def test_drop_small_blobs():
    water = np.zeros((10, 10), bool)
    water[0:5, 0:5] = True          # 25 px
    water[8, 8] = True              # 1 px
    out = drop_small_blobs(water, 10)
    assert out.sum() == 25


def test_mndwi_sign():
    img = np.zeros((6, 2, 2), np.uint16)
    img[1] = 1000                   # green
    img[4] = [[200, 200], [3000, 3000]]   # SWIR1: low = water, high = land
    m = mndwi(img)
    assert (m[0] > 0).all() and (m[1] < 0).all()


def test_tiling_and_stats():
    img = np.ones((6, 600, 520), np.uint16)
    img[:, :100, :] = 0             # no-data strip
    lbl = np.zeros((600, 520), np.uint8)
    lbl[:, 260:] = 1
    chips = list(tile_array(img, lbl, 256))
    assert len(chips) == 4          # 2 rows x 2 cols of full 256 windows
    r, c, ci, cl = chips[0]
    assert (r, c) == (0, 0) and ci.shape == (6, 256, 256) and cl.shape == (256, 256)
    assert (cl[:100] == IGNORE).all()
    nodata, unknown, water = chip_stats(ci, cl)
    assert abs(nodata - 100 / 256) < 1e-6 and water == 0.0


def test_select_chips_rules():
    rng = np.random.default_rng(0)
    stats = [(0.5, 0.0, 0.5), (0.0, 0.9, 0.5), (0.0, 0.0, 0.5)] + [(0.0, 0.0, 0.0)] * 100
    keep_test = select_chips(stats, "test", rng)
    keep_train = select_chips(stats, "train", rng)
    assert 0 not in keep_test and 1 not in keep_test and 2 in keep_test
    assert len(keep_test) == 101
    assert 2 in keep_train and 10 < len(keep_train) < 60     # ~25% of the 100 pure-land chips


def test_metrics():
    lbl = np.array([[1, 1, 0, IGNORE]], np.uint8)
    pred = np.array([[1, 0, 1, 1]], bool)
    tp, fp, fn, tn = confusion(pred, lbl)
    assert (tp, fp, fn, tn) == (1, 1, 1, 0)
    s = scores(tp, fp, fn, tn)
    assert abs(s["iou"] - 1 / 3) < 1e-9 and abs(s["f1"] - 0.5) < 1e-9 and s["area_err_pct"] == 0


def test_baselines_find_water():
    img = np.full((6, 64, 64), 1000, np.uint16)
    img[4, :, :32] = 200            # left half: water (low SWIR)
    img[4, :, 32:] = 3000
    for fn in (mndwi_zero, mndwi_otsu):
        pred = fn(img)
        assert pred[:, :32].all() and not pred[:, 32:].any()


def test_apply_fix_boxes():
    img = np.full((6, 8, 8), 1000, np.uint16)
    jrc = np.zeros((8, 8), np.uint8)
    lbl = apply_fix(img, jrc, {"source": "jrc", "add": [[0, 2, 0, 8]], "ignore": [[7, 8, 7, 8]]})
    assert lbl[:2].all() and lbl[7, 7] == IGNORE and lbl[4, 4] == 0


def test_trend_helpers():
    assert direction(2.0, 0.01) == "expanding"
    assert direction(-2.0, 0.01) == "shrinking"
    assert direction(2.0, 0.2) == "stable"
    s = pd.Series([10.0, 12.0], index=[2009, 2024])
    assert value_near(s, 2010) == (10.0, 2009)
    assert value_near(s, 2025) == (12.0, 2024)
    assert confidence(0.9, True, np.nan) == "high"
    assert confidence(0.9, False, np.nan) == "low"
    assert confidence(0.7, True, 0.5) == "medium"


def test_analyse_ranks_expanding_lake_first():
    years = np.arange(1984, 2026)
    rows = []
    for y in years:
        rows.append({"lake_id": "growing", "year": y, "area_km2": 100 + 3 * max(0, y - 2010), "reliable": True})
        rows.append({"lake_id": "flat", "year": y, "area_km2": 50 + (y % 2), "reliable": True})
    trends, ranking = analyse(pd.DataFrame(rows), None, None, {}, {})
    top = ranking.iloc[0]
    assert top.lake_id == "growing" and top.direction == "expanding" and top["rank"] == 1
    assert ranking.set_index("lake_id").loc["flat", "direction"] == "stable"
    assert set(trends.window) == {"1984-2025", "2010-2025"}


def test_read_dahiti_formats(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text("# DAHITI water level\ndate,height\n2015-01-03,972.10\n2015-06-01,972.50\n2016-02-01,973.0\n")
    b = tmp_path / "b.txt"
    b.write_text("% comment\n2015.0  972.10  0.05\n2015.5  972.50  0.04\n2016.1  973.00  0.05\n".replace("%", "#"))
    for f in (a, b):
        df = read_dahiti(f)
        assert len(df) == 3 and df.height_m.iloc[-1] == 973.0
        assert list(yearly_levels(df).index) == [2015, 2016]


def test_cv_folds_never_touch_test_lakes():
    from src.model.cv import FOLDS
    from src.model.train import DEV_LAKES
    held = [lk for f in FOLDS for lk in f]
    assert sorted(held) == sorted(DEV_LAKES)            # every development lake is held out exactly once
    assert not {"nakuru", "magadi", "ol_bolossat"} & set(held)


def test_cv_summary_picks_best_mean_epoch():
    from src.model.cv import summarise
    rows = []
    for fold, lakes in enumerate([["a", "b"], ["c", "d"]], start=1):
        for epoch, iou in enumerate([0.5, 0.9, 0.7]):
            for lk in lakes:
                rows.append({"fold": fold, "epoch": epoch, "lake_id": lk, "iou": iou, "f1": iou,
                             "precision": iou, "recall": iou, "area_err_pct": 0.0})
    best, curve, table = summarise(pd.DataFrame(rows), [])
    assert best == 1 and abs(curve[1] - 0.9) < 1e-9
    assert set(table[table.method == "unet"].lake_id) >= {"a", "b", "c", "d", "MEAN", "STD"}
