"""Checks that run without the raw CT data (python -m pytest): grey-value calibration and seeding on a
synthetic three-phase volume, and completeness of the metadata records."""
import json

import numpy as np
import pytest

from conftest import ROOT, load
from config import SAMPLES


@pytest.fixture(scope="module")
def s02():
    return load("02_prepare_annotations.py")


@pytest.fixture(scope="module")
def phantom():
    """Air-filled pores (grey value 12 000), soil matrix (35 000) and dense minerals (52 000), with noise."""
    rng = np.random.default_rng(0)
    truth = np.ones((60, 128, 128), np.uint8)              # 1 = matrix
    zz, yy, xx = np.mgrid[:60, :128, :128]
    for cy, cx, r in [(30, 30, 14), (90, 40, 10), (60, 100, 18)]:
        truth[(yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2] = 3   # pores (cylinders through the stack)
    for cy, cx, r in [(100, 100, 9), (20, 90, 7)]:
        truth[(yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2] = 2   # dense minerals
    grey = np.choose(truth, [0, 35000, 52000, 12000]).astype(np.float32)
    grey += rng.normal(0, 1500, grey.shape)
    return np.clip(grey, 0, 65000).astype(np.uint16), truth


def test_calibration_finds_pore_and_matrix_peaks(s02, phantom):
    vol, _ = phantom
    pore, matrix, noise, _, _ = s02.calibrate(vol)
    assert pore == pytest.approx(12000, abs=500)
    assert matrix == pytest.approx(35000, abs=500)
    assert 1000 < noise < 2000


def test_calibrated_scale_and_seeds(s02, phantom):
    vol, truth = phantom
    pore, matrix, _, _, _ = s02.calibrate(vol)
    n = s02.calibrated(vol[30], pore, matrix)
    assert np.median(n[truth[30] == 3]) == pytest.approx(0.0, abs=0.05)
    assert np.median(n[truth[30] == 1]) == pytest.approx(1.0, abs=0.05)
    seeds = s02.seed_slice(vol[30], pore, matrix)
    labelled = seeds > 0
    assert labelled.sum() > 0.2 * labelled.size
    assert np.mean(seeds[labelled] == truth[30][labelled]) > 0.99   # seeds are confident interiors


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_metadata_record_is_complete(name):
    rec = json.loads((ROOT / "metadata" / f"{SAMPLES[name]['id']}.json").read_text())
    for key in ("identifier", "title", "description", "creators", "sample", "acquisition", "files"):
        assert rec.get(key), f"{name}: missing {key}"
