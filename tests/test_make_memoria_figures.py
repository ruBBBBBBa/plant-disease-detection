"""Tests de las utilidades de ``scripts/make_memoria_figures.py`` con datos sintéticos."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1] / "scripts/make_memoria_figures.py"
spec = importlib.util.spec_from_file_location("make_memoria_figures", path)
mmf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mmf)


def synthetic_leaf() -> np.ndarray:
    """Hoja verde con una lesión marrón sobre fondo gris (BGR)."""
    image = np.full((96, 96, 3), 150, np.uint8)
    cv2.ellipse(image, (48, 48), (32, 22), 0, 0, 360, (40, 140, 50), -1)
    cv2.circle(image, (60, 48), 8, (40, 80, 140), -1)
    return image


def test_kmeans_clusters_reproduces_pipeline_mask() -> None:
    # La propia función comprueba (assert) que su máscara es la de seg.segment_kmeans.
    labels, centers, roles, share = mmf.kmeans_clusters(synthetic_leaf(), 3, 0.3, "ab", 42)
    assert labels.shape == (96, 96) and centers.shape == (3, 2)
    assert roles.count("fondo") >= 1 and "hoja (verde)" in roles
    assert share.sum() == pytest.approx(1.0)


def test_lost_fraction_counts_leaf_pixels_left_out() -> None:
    leaf = np.zeros((10, 10), np.uint8)
    leaf[:, :5] = 255
    other = np.zeros_like(leaf)
    other[:, :4] = 255
    assert mmf.lost_fraction(leaf, other) == pytest.approx(0.2)
    assert mmf.lost_fraction(np.zeros_like(leaf), other) == 0.0


def test_recall_by_disease_matches_hits_per_class() -> None:
    pred = pd.DataFrame(
        {
            "disease_name": ["healthy", "healthy", "late_blight", "late_blight"],
            "y_true": [0, 0, 1, 1],
            "y_pred": [0, 1, 1, 1],
        }
    )
    out = {r["disease_name"]: r for r in mmf.recall_by_disease(pred)}
    assert out["healthy"] == {"disease_name": "healthy", "n": 2, "recall": 0.5}
    assert out["late_blight"]["recall"] == 1.0


def test_first_run_stops_at_first_gap() -> None:
    assert mmf.first_run(np.array([3, 4, 5, 9, 10])) == (3, 6)
    assert mmf.first_run(np.array([7, 8])) == (7, 9)
