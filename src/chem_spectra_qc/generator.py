"""Deterministic synthetic FTIR-like analytical spectroscopy dataset with batch drift.

Simulates 4 QC material states across 400 wavenumbers (600 to 4000 cm^-1):
  0: Pure Reference Material
  1: Moisture / Hydration Drift (broad O-H band around 3400 cm^-1 + minor shift)
  2: Solvent Impurity (extra C=O / C-H peaks around 1720 & 2920 cm^-1)
  3: Thermal Degradation (reduced ester band + broadened fingerprint region 1150-1350 cm^-1)

Crucially, the dataset creates a realistic **cross-instrument / unseen-batch domain shift**:
  - Training batches (Batch A, n=240): mild baseline tilt and path-length scatter
  - Holdout test batches (Batch B, n=160): stronger curved fluorescence baseline, reversed
    tilt, and multiplicative scatter shifts — exposing models that memorize baselines!
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

CLASS_NAMES = [
    "Pure Reference",
    "Moisture Drift",
    "Solvent Impurity",
    "Thermal Degradation",
]


@dataclass(frozen=True)
class SpectralDataset:
    wavenumbers: np.ndarray  # shape (n_points,)
    x_train: np.ndarray      # shape (n_train, n_points)
    y_train: np.ndarray      # shape (n_train,)
    x_test: np.ndarray       # shape (n_test, n_points)
    y_test: np.ndarray       # shape (n_test,)
    class_names: list[str]


def _gaussian(x: np.ndarray, center: float, width: float, height: float) -> np.ndarray:
    return height * np.exp(-0.5 * ((x - center) / width) ** 2)


def _pure_chemical_spectrum(wavenumbers: np.ndarray, class_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Generate realistic subtle QC absorption peaks (2-5% impurity / early degradation)."""
    jitter = lambda s: rng.normal(0.0, s)
    # Shared strong backbone fingerprint peaks (C-H, C-O, skeletal vibrations)
    spec = (
        _gaussian(wavenumbers, 1050 + jitter(5), 42, 0.80 + jitter(0.04))
        + _gaussian(wavenumbers, 1460 + jitter(5), 35, 0.65 + jitter(0.04))
        + _gaussian(wavenumbers, 1650 + jitter(4), 28, 0.72 + jitter(0.04))
        + _gaussian(wavenumbers, 2860 + jitter(6), 46, 0.56 + jitter(0.04))
    )

    if class_idx == 1:  # Subtle Moisture / Hydration Drift (broad O-H stretch)
        spec += _gaussian(wavenumbers, 3380 + jitter(12), 145, 0.17 + jitter(0.02))
        spec += _gaussian(wavenumbers, 1640 + jitter(5), 35, 0.09 + jitter(0.015))
    elif class_idx == 2:  # Trace Solvent Impurity (3-5% residual carbonyl/alkyl)
        spec += _gaussian(wavenumbers, 1735 + jitter(4), 26, 0.21 + jitter(0.02))
        spec += _gaussian(wavenumbers, 2945 + jitter(5), 32, 0.18 + jitter(0.015))
    elif class_idx == 3:  # Early Thermal Degradation (slight backbone loss + oxidation band)
        spec -= _gaussian(wavenumbers, 1650 + jitter(4), 28, 0.10 + jitter(0.015))
        spec += _gaussian(wavenumbers, 1240 + jitter(8), 78, 0.16 + jitter(0.02))
        spec += _gaussian(wavenumbers, 1785 + jitter(5), 30, 0.12 + jitter(0.015))

    return np.clip(spec, 0.0, None)


def _apply_instrument_artifacts(
    clean_spec: np.ndarray,
    wavenumbers: np.ndarray,
    is_shifted_batch: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add realistic path-length scatter, curved fluorescence baseline, and detector noise."""
    u = np.linspace(-1.0, 1.0, len(wavenumbers))

    if not is_shifted_batch:
        # Calibration Instrument A: moderate positive slope & scatter
        scatter = rng.uniform(0.75, 1.30)
        offset = rng.uniform(0.10, 0.45)
        slope = rng.uniform(0.10, 0.55)
        curve = rng.uniform(0.05, 0.28)
        noise_sd = 0.032
    else:
        # Unseen Production Instrument B: strong fluorescence background, reversed tilt & scatter shift
        scatter = rng.uniform(0.45, 1.85)
        offset = rng.uniform(0.70, 1.80)
        slope = rng.uniform(-1.10, -0.25)
        curve = rng.uniform(0.45, 1.05)
        noise_sd = 0.045

    baseline = offset + slope * u + curve * (u**2)
    noise = rng.normal(0.0, noise_sd, size=len(wavenumbers))
    return scatter * clean_spec + baseline + noise


def generate_spectral_dataset(
    n_train_per_class: int = 60,
    n_test_per_class: int = 40,
    n_points: int = 400,
    seed: int = 42,
) -> SpectralDataset:
    """Build deterministic training (Instrument A) and shifted holdout (Instrument B) spectra."""
    rng = np.random.default_rng(seed)
    wavenumbers = np.linspace(600.0, 4000.0, n_points)

    x_tr, y_tr = [], []
    x_te, y_te = [], []

    for cls_idx in range(len(CLASS_NAMES)):
        for _ in range(n_train_per_class):
            clean = _pure_chemical_spectrum(wavenumbers, cls_idx, rng)
            x_tr.append(_apply_instrument_artifacts(clean, wavenumbers, is_shifted_batch=False, rng=rng))
            y_tr.append(cls_idx)
        for _ in range(n_test_per_class):
            clean = _pure_chemical_spectrum(wavenumbers, cls_idx, rng)
            x_te.append(_apply_instrument_artifacts(clean, wavenumbers, is_shifted_batch=True, rng=rng))
            y_te.append(cls_idx)

    return SpectralDataset(
        wavenumbers=wavenumbers,
        x_train=np.asarray(x_tr, dtype=float),
        y_train=np.asarray(y_tr, dtype=int),
        x_test=np.asarray(x_te, dtype=float),
        y_test=np.asarray(y_te, dtype=int),
        class_names=list(CLASS_NAMES),
    )
