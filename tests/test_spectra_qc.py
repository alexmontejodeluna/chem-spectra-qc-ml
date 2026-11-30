"""Automated tests for Savitzky-Golay, baseline removal, SNV, and unseen-batch ablation."""

from __future__ import annotations

import numpy as np

from chem_spectra_qc.models import run_ablation_benchmark
from chem_spectra_qc.preprocessing import (
    apply_baseline_correction,
    apply_savitzky_golay,
    apply_snv,
    savitzky_golay_kernel,
)


def test_savitzky_golay_preserves_quadratic_and_reduces_noise() -> None:
    kernel = savitzky_golay_kernel(window_length=11, polyorder=2)
    assert np.isclose(np.sum(kernel), 1.0, atol=1e-10)

    rng = np.random.default_rng(0)
    x = np.linspace(-1.0, 1.0, 200)
    clean = 0.5 * (x**2) + 0.3 * x + 1.0
    noisy = clean + rng.normal(0.0, 0.08, size=len(x))
    smoothed = apply_savitzky_golay(noisy[None, :], window_length=11, polyorder=2)[0]

    # Interior RMSE must drop substantially after smoothing
    raw_rmse = np.sqrt(np.mean((noisy[10:-10] - clean[10:-10]) ** 2))
    sm_rmse = np.sqrt(np.mean((smoothed[10:-10] - clean[10:-10]) ** 2))
    assert sm_rmse < raw_rmse * 0.65


def test_baseline_and_snv_remove_multiplicative_and_additive_drift() -> None:
    wn = np.linspace(600.0, 4000.0, 400)
    u = np.linspace(-1.0, 1.0, 400)
    peak = np.exp(-0.5 * ((wn - 1650.0) / 40.0) ** 2)

    spec_a = 1.0 * peak + (0.1 + 0.2 * u + 0.05 * u**2)
    spec_b = 1.8 * peak + (0.9 - 0.5 * u + 0.45 * u**2)

    proc = apply_snv(apply_baseline_correction(np.vstack([spec_a, spec_b]), degree=2))
    corr = float(np.corrcoef(proc[0], proc[1])[0, 1])
    assert corr > 0.995


def test_full_chemometrics_massively_outperforms_raw_on_shifted_instrument() -> None:
    report = run_ablation_benchmark(seed=42)
    raw = report["ablation"]["raw_spectra"]
    full = report["ablation"]["full_chemometrics"]

    assert full["test_accuracy"] >= 0.95
    assert full["test_macro_f1"] >= 0.95
    assert full["test_accuracy"] - raw["test_accuracy"] >= 0.20
    # On raw shifted spectra, pure reference batches suffer massive false rejections
    assert raw["per_class_recall"]["Pure Reference"] <= 0.25
    assert full["per_class_recall"]["Pure Reference"] >= 0.95
