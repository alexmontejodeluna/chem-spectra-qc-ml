"""Publication-grade 4-panel chemometrics preprocessing & PCA ablation dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def render_spectra_dashboard(report: dict[str, Any], output_path: Path) -> Path:
    ablation = report["ablation"]
    wn = report["wavenumbers"]
    samples = report["processed_samples"]
    projs = report["projections"]
    classes = report["dataset_summary"]["classes"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1 (Top-Left): Instrument A vs Shifted Instrument B (Raw vs Preprocessed)
    ax1 = axes[0, 0]
    ax1.set_facecolor("#F8FAFC")
    ax1.plot(wn, samples["raw_spectra"]["train_sample"], color="#94A3B8", linewidth=1.4, linestyle="--", alpha=0.9, label="Raw — Instrument A (Train)")
    ax1.plot(wn, samples["raw_spectra"]["test_sample"], color="#DC2626", linewidth=1.5, linestyle="--", alpha=0.85, label="Raw — Instrument B (Shifted)")
    # Shift preprocessed curves slightly downward or plot cleanly on twin y-axis? Plotting SNV cleanly scaled on twin axis keeps peaks crisp!
    ax1_r = ax1.twinx()
    ax1_r.plot(wn, samples["full_chemometrics"]["train_sample"], color="#0F766E", linewidth=1.8, alpha=0.95, label="Preprocessed — Inst. A")
    ax1_r.plot(wn, samples["full_chemometrics"]["test_sample"], color="#2563EB", linewidth=1.5, linestyle=":", alpha=0.95, label="Preprocessed — Inst. B (Aligned)")

    ax1.invert_xaxis()  # Standard FTIR convention: 4000 -> 600 cm^-1
    ax1.set_xlabel("Wavenumber (cm⁻¹)", fontsize=9.2, color="#334155")
    ax1.set_ylabel("Raw Absorbance (a.u.)", fontsize=8.8, color="#991B1B")
    ax1_r.set_ylabel("SNV Normalized Intensity", fontsize=8.8, color="#1D4ED8")
    ax1.set_title(
        "1. Cross-Instrument Drift Removal (Same Pure Reference)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=8,
    )
    ax1.grid(True, linestyle="--", alpha=0.32, color="#94A3B8")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", fontsize=7.3, ncol=2)

    # Panel 2 (Top-Right): Preprocessing Ablation Bar Chart (Same PCA+Ridge Model!)
    ax2 = axes[0, 1]
    ax2.set_facecolor("#F8FAFC")
    modes = [
        ("raw_spectra", "Raw\nSpectra"),
        ("smoothed_only", "Savitzky-Golay\nOnly"),
        ("baseline_corrected", "SG + Baseline\nRemoval"),
        ("full_chemometrics", "SG + Baseline\n+ SNV (Full)"),
    ]
    x = np.arange(len(modes))
    w = 0.34
    accs = [ablation[k]["test_accuracy"] * 100 for k, _ in modes]
    f1s = [ablation[k]["test_macro_f1"] * 100 for k, _ in modes]

    b1 = ax2.bar(x - w / 2, accs, w, label="Unseen Instrument B Accuracy (%)", color="#2563EB", alpha=0.90)
    b2 = ax2.bar(x + w / 2, f1s, w, label="Unseen Instrument B Macro-F1 (%)", color="#059669", alpha=0.90)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.6,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0F172A",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in modes], fontsize=8.3, color="#1E293B")
    ax2.set_ylim(0, 124)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Holdout Score (%)", fontsize=9.2, color="#334155")
    ax2.set_title(
        "2. Same Classifier, 4 Pipelines — Domain Preprocessing Ablation",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=8,
    )
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", fontsize=7.8, ncol=2)

    # Panel 3 & 4: PCA Score Plots on Shifted Holdout Instrument B (Raw vs Full Chemometrics)
    palette = ["#0F766E", "#2563EB", "#D97706", "#DC2626"]
    for ax, key, title in (
        (axes[1, 0], "raw_spectra", "3. PCA on Raw Shifted Spectra (Baseline Dominates Variance)"),
        (axes[1, 1], "full_chemometrics", "4. PCA After SG + Baseline + SNV (Clean Chemical Separation)"),
    ):
        ax.set_facecolor("#F8FAFC")
        pc = projs[key]["test_pc"]
        yt = projs[key]["y_test"]
        for c_idx, c_name in enumerate(classes):
            mask = yt == c_idx
            ax.scatter(
                pc[mask, 0],
                pc[mask, 1],
                s=34,
                alpha=0.84,
                color=palette[c_idx],
                edgecolor="#FFFFFF",
                linewidth=0.5,
                label=c_name,
            )
        ax.set_xlabel("PC1", fontsize=9.2, color="#334155")
        ax.set_ylabel("PC2", fontsize=9.2, color="#334155")
        ax.set_title(title, fontsize=10.3, fontweight="bold", color="#0F172A", loc="left", pad=8)
        ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
        ax.legend(loc="best", frameon=True, facecolor="#FFFFFF", fontsize=7.6)

    raw_acc = ablation["raw_spectra"]["test_accuracy"] * 100
    full_acc = ablation["full_chemometrics"]["test_accuracy"] * 100
    gain = full_acc - raw_acc

    fig.suptitle(
        "Chem Spectra QC ML — Analytical Spectroscopy Preprocessing (SG + Baseline + SNV) & PCA Ablation",
        fontsize=12.9,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.text(
        0.5,
        0.946,
        f"Train: Instrument A (n=240) → Test: Shifted Instrument B (n=160, 4 QC classes)  |  "
        f"Unseen-Batch Accuracy: {raw_acc:.1f}% (Raw) → {full_acc:.1f}% (Full Chemometrics, +{gain:.1f} pp)",
        ha="center",
        fontsize=9.1,
        color="#475569",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return output_path
