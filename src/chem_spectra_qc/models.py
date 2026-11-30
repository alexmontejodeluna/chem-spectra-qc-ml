"""Pure-NumPy SVD PCA + L2-regularized Ridge Classifier and unseen-batch ablation engine."""

from __future__ import annotations

from typing import Any

import numpy as np

from .generator import SpectralDataset, generate_spectral_dataset
from .preprocessing import preprocess_pipeline

ABLATION_MODES = (
    "raw_spectra",
    "smoothed_only",
    "baseline_corrected",
    "full_chemometrics",
)


class PCARidgeClassifier:
    """SVD PCA projection + L2-regularized multi-class Ridge classifier (pure NumPy)."""

    def __init__(self, n_components: int = 8, alpha: float = 1.0) -> None:
        self.n_components = n_components
        self.alpha = alpha
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.n_classes_: int = 0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PCARidgeClassifier":
        self.mean_ = np.mean(x, axis=0, keepdims=True)
        xc = x - self.mean_
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k]
        var = (s**2) / max(1, x.shape[0] - 1)
        self.explained_variance_ratio_ = var[:k] / np.sum(var)

        z = xc @ self.components_.T
        z_aug = np.hstack([z, np.ones((z.shape[0], 1))])
        self.n_classes_ = int(np.max(y)) + 1
        y_onehot = np.eye(self.n_classes_)[y]

        reg = np.eye(z_aug.shape[1]) * self.alpha
        reg[-1, -1] = 0.0  # Do not regularize bias term
        self.weights_ = np.linalg.solve(z_aug.T @ z_aug + reg, z_aug.T @ y_onehot)
        return self

    def project(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        return (x - self.mean_) @ self.components_.T

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None
        z = self.project(x)
        z_aug = np.hstack([z, np.ones((z.shape[0], 1))])
        scores = z_aug @ self.weights_
        return np.argmax(scores, axis=1)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> dict[str, Any]:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1

    accuracy = float(np.trace(cm) / np.sum(cm))
    f1s: list[float] = []
    recalls: list[float] = []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
        recalls.append(rec)

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class_recall": [round(r, 4) for r in recalls],
        "confusion_matrix": cm.tolist(),
    }


def run_ablation_benchmark(
    dataset: SpectralDataset | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate the EXACT same PCA + Ridge classifier across all 4 preprocessing pipelines."""
    ds = dataset or generate_spectral_dataset(seed=seed)
    results: dict[str, Any] = {}
    projections: dict[str, dict[str, np.ndarray]] = {}
    processed_samples: dict[str, dict[str, np.ndarray]] = {}

    for mode in ABLATION_MODES:
        x_tr_p = preprocess_pipeline(ds.x_train, mode=mode)
        x_te_p = preprocess_pipeline(ds.x_test, mode=mode)

        clf = PCARidgeClassifier(n_components=6, alpha=0.2).fit(x_tr_p, ds.y_train)
        tr_pred = clf.predict(x_tr_p)
        te_pred = clf.predict(x_te_p)

        tr_m = compute_classification_metrics(ds.y_train, tr_pred, len(ds.class_names))
        te_m = compute_classification_metrics(ds.y_test, te_pred, len(ds.class_names))

        results[mode] = {
            "train_accuracy": tr_m["accuracy"],
            "test_accuracy": te_m["accuracy"],
            "test_macro_f1": te_m["macro_f1"],
            "per_class_recall": dict(zip(ds.class_names, te_m["per_class_recall"])),
            "confusion_matrix": te_m["confusion_matrix"],
            "pc1_pc2_variance_pct": round(float(np.sum(clf.explained_variance_ratio_[:2]) * 100.0), 1),
        }

        if mode in ("raw_spectra", "full_chemometrics"):
            projections[mode] = {
                "test_pc": clf.project(x_te_p)[:, :2],
                "y_test": ds.y_test,
            }
            processed_samples[mode] = {
                "train_sample": x_tr_p[0],
                "test_sample": x_te_p[0],
            }

    return {
        "dataset_summary": {
            "wavenumbers": len(ds.wavenumbers),
            "train_samples_instrument_a": len(ds.y_train),
            "test_samples_instrument_b_shifted": len(ds.y_test),
            "classes": ds.class_names,
        },
        "ablation": results,
        "wavenumbers": ds.wavenumbers,
        "projections": projections,
        "processed_samples": processed_samples,
    }
