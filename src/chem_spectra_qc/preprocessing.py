"""Pure-NumPy chemometrics preprocessing: Savitzky-Golay, Asymmetric Baseline, and SNV."""

from __future__ import annotations

import numpy as np


def savitzky_golay_kernel(window_length: int = 11, polyorder: int = 2) -> np.ndarray:
    """Compute exact Savitzky-Golay smoothing convolution weights via least-squares Vandermonde."""
    if window_length % 2 == 0 or window_length < polyorder + 2:
        raise ValueError("window_length must be odd and >= polyorder + 2")
    half = window_length // 2
    x = np.arange(-half, half + 1, dtype=float)
    vand = np.vander(x, N=polyorder + 1, increasing=True)
    # Center-row of pseudoinverse gives exact smoothing kernel
    pinv = np.linalg.pinv(vand)
    return pinv[0]


def apply_savitzky_golay(spectra: np.ndarray, window_length: int = 11, polyorder: int = 2) -> np.ndarray:
    """Apply Savitzky-Golay polynomial smoothing along the wavenumber axis."""
    kernel = savitzky_golay_kernel(window_length=window_length, polyorder=polyorder)
    half = window_length // 2
    out = np.empty_like(spectra, dtype=float)
    for i in range(spectra.shape[0]):
        padded = np.pad(spectra[i], (half, half), mode="edge")
        out[i] = np.convolve(padded, kernel[::-1], mode="valid")
    return out


def asymmetric_poly_baseline(
    spectrum: np.ndarray,
    degree: int = 2,
    n_iter: int = 12,
    asymmetry: float = 0.04,
) -> np.ndarray:
    """Iteratively reweighted asymmetric polynomial baseline estimation (ignores positive peaks)."""
    n = len(spectrum)
    u = np.linspace(-1.0, 1.0, n)
    vand = np.vander(u, N=degree + 1, increasing=True)
    weights = np.ones(n, dtype=float)
    baseline = np.zeros(n, dtype=float)

    for _ in range(n_iter):
        w_sqrt = np.sqrt(weights)[:, None]
        coeffs, _, _, _ = np.linalg.lstsq(vand * w_sqrt, spectrum * w_sqrt[:, 0], rcond=None)
        baseline = vand @ coeffs
        residual = spectrum - baseline
        # Down-weight positive absorption peaks heavily; keep baseline troughs at weight 1.0
        weights = np.where(residual > 0.0, asymmetry, 1.0)

    return baseline


def apply_baseline_correction(spectra: np.ndarray, degree: int = 2) -> np.ndarray:
    """Subtract asymmetric polynomial fluorescence/tilt baseline from each spectrum."""
    out = np.empty_like(spectra, dtype=float)
    for i in range(spectra.shape[0]):
        base = asymmetric_poly_baseline(spectra[i], degree=degree)
        out[i] = spectra[i] - base
    return out


def apply_snv(spectra: np.ndarray) -> np.ndarray:
    """Standard Normal Variate (SNV): per-spectrum zero-mean, unit-variance scatter removal."""
    means = np.mean(spectra, axis=1, keepdims=True)
    stds = np.std(spectra, axis=1, keepdims=True)
    stds = np.where(stds < 1e-8, 1.0, stds)
    return (spectra - means) / stds


def preprocess_pipeline(spectra: np.ndarray, mode: str) -> np.ndarray:
    """Run one of the 4 ablation preprocessing pipelines cleanly (per-sample, zero leakage)."""
    if mode == "raw_spectra":
        return np.array(spectra, dtype=float, copy=True)
    if mode == "smoothed_only":
        return apply_savitzky_golay(spectra, window_length=11, polyorder=2)
    if mode == "baseline_corrected":
        sm = apply_savitzky_golay(spectra, window_length=11, polyorder=2)
        return apply_baseline_correction(sm, degree=2)
    if mode == "full_chemometrics":
        sm = apply_savitzky_golay(spectra, window_length=11, polyorder=2)
        bc = apply_baseline_correction(sm, degree=2)
        return apply_snv(bc)
    raise ValueError(f"Unknown preprocessing mode: {mode}")
