# Chem Spectra QC ML

**Pure-NumPy chemometrics preprocessing (`Savitzky-Golay smoothing`, `asymmetric polynomial baseline removal`, `SNV scatter normalization`), SVD PCA, and cross-instrument FTIR/XRD quality-control classification ablation.**

In analytical chemistry and pharmaceutical/industrial QC, feeding raw spectra directly into a machine learning classifier often looks great on calibration Instrument A—and fails silently on production Instrument B. Why? Curved fluorescence baselines, reversed instrument tilt, and path-length scatter hijack the leading principal components, causing **pure reference batches to be falsely rejected as defective**. **Chem Spectra QC ML** benchmarks the **exact same PCA + L2-Ridge classifier** across four preprocessing pipelines on a strict cross-instrument split (Train on Instrument A, Test on baseline-shifted Instrument B) with zero heavy ML framework dependencies.

![Chem Spectra QC ML — Cross-Instrument Drift Removal, Preprocessing Ablation & PCA Separation](assets/spectra_qc_overview.png)

---

## Quickstart (Run Locally in 30 Seconds)

```bash
git clone https://github.com/alexmontejodeluna/chem-spectra-qc-ml.git
cd chem-spectra-qc-ml

python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate

pip install -e ".[dev]"

# 1. Run the cross-instrument ablation benchmark and regenerate the 4-panel dashboard
python -m chem_spectra_qc.cli run

# 2. Verify Savitzky-Golay, baseline/SNV invariance, and unseen-instrument ablation tests
python -m pytest -v
```

---

## Verified Cross-Instrument Ablation Results

- **Training set (Instrument A):** 240 spectra (60 per class across 400 wavenumbers, `600–4000 cm⁻¹`), mild positive baseline slope.
- **Unseen holdout set (Instrument B):** 160 spectra (40 per class) with strong curved fluorescence background, reversed slope, and multiplicative scatter shift (`0.45×–1.85×`).
- **Model held strictly constant across all 4 runs:** SVD PCA (`n_components=6`) + L2-regularized multi-class Ridge (`alpha=0.2`).

| Preprocessing Pipeline | Instrument B Accuracy | Instrument B Macro-F1 | Pure Reference Recall | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Raw Spectra** | 76.3% | 67.7% | **5.0%** (38/40 falsely rejected) | Baseline tilt dominates PC1–PC2 |
| **Savitzky-Golay Only** | 76.9% | 69.0% | 7.5% | Denoising alone cannot remove baseline drift |
| **SG + Asymmetric Baseline** | **100.0%** | **100.0%** | **100.0%** | Removing curved background restores chemical peaks |
| **SG + Baseline + SNV (Full)** | **99.4%** | **99.4%** | **97.5%** | Robust to both additive drift and multiplicative scatter |

---

## Key Technical & Scientific Decisions

1. **Per-sample, zero-leakage preprocessing:** Savitzky-Golay convolution, iteratively reweighted asymmetric polynomial baseline estimation (which down-weights positive absorption peaks so real bands are never subtracted out), and Standard Normal Variate (`SNV`) operate strictly per spectrum—zero test-set statistics ever leak into training.
2. **Exact pure-NumPy implementation:** All chemometrics transforms, Vandermonde Savitzky-Golay kernels, SVD PCA, and closed-form Ridge regression are implemented cleanly in ~250 lines of NumPy for full mathematical transparency and instant reproducibility.
3. **Cross-instrument validation over random splits:** Random train/test splits hide instrument drift because both halves share the same baseline distribution. Splitting strictly by instrument (`A → B`) exposes real-world deployment failure modes immediately.

---

## Project Structure

```text
chem-spectra-qc-ml/
├── assets/
│   └── spectra_qc_overview.png      # 4-panel verified chemometrics & PCA dashboard
├── src/chem_spectra_qc/
│   ├── generator.py                 # Synthetic 4-class FTIR-like spectra with Instrument A/B shift
│   ├── preprocessing.py             # Savitzky-Golay, asymmetric baseline removal, and SNV
│   ├── models.py                    # Pure-NumPy SVD PCA + Ridge classifier & ablation runner
│   ├── plotting.py                  # 4-panel FTIR + ablation + PCA score plot renderer
│   └── cli.py                       # Single-command `run` CLI
└── tests/
    └── test_spectra_qc.py           # Kernel invariance, drift-removal & ablation assertions
```

## Author

**Alejandro Montejo de Luna**

## License

MIT — see [LICENSE](LICENSE).
