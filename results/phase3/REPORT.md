# Phase 3 Report: Feature Extraction and Classical Classifiers

All numbers come from `tables/feature_info.json`, `tables/p3_metrics_<model>.json`,
`tables/p3_table_model_comparison.csv`, `tables/p3_table_per_class.csv`,
`tables/p3_accuracy_vs_snr.csv` and `tables/p3_table_hyperparameter_search.csv`, produced by

```
python scripts/phase3_extract_features.py [--quick]   # 40,000 frames, 0.19 ms/frame
python scripts/phase3_train_classical.py [--quick]    # about 5 min on a laptop CPU
```

## 1. Objective
Extract a hand-crafted feature vector per frame and train KNN, SVM, Random Forest and XGBoost.
Report accuracy and macro-F1 against SNR on the fixed Phase 2 test split.

## 2. Preprocessing and features (`src/ntn/features/`)
Each frame goes through DC removal and unit-power normalisation, so absolute received level
(which depends on fading and the SIR/SNR draw) cannot be used. A Hann window is applied inside
every FFT-based feature. The vector has **84 features**:

| Group | Count | Features |
|---|---|---|
| Statistical | 12 | mean, variance, skewness and kurtosis of \|x\|; RMS, skewness and kurtosis of I and Q; PAPR (dB); crest factor |
| Cumulants | 6 | \|C20\|, \|C40\|, \|C41\|, \|C42\|, \|C61\|, \|C63\|, each normalised by C21^(p/2) |
| Spectral | 42 | entropy, centroid, spread, flatness, shape kurtosis, 99 % occupied bandwidth, peak-to-median ratio, number of peaks > median + 10 dB, NTN-band to out-of-band ratio, guard-band fraction, and a 32-band log-PSD |
| Time-frequency | 24 | power CV (burstiness), max/min short-time power, duty estimate, power kurtosis, spectrogram entropy, peak-frequency std (hopping indicator), spectral kurtosis (max, mean), and the mean share and CV of 8 sub-bands |

Notes:
- Two features from the specification are constant after normalisation and are left out,
  because they carry no information: the overall RMS of |x| (identically 1) and |C21|
  (identically 1). RMS is kept per quadrature instead.
- The Welch PSD uses 128 points with 50 % overlap; the spectrogram uses a 64-point STFT with
  hop 16. Neither applies per-segment detrending (see the Phase 1 DC-notch finding).

**Feature validation** (`tests/test_features.py`):
- QPSK and 16QAM give normalised |C40| and |C42| matching theory (1.00 and 0.68) to within 0.02.
- Complex Gaussian noise gives higher-order cumulants below 0.05.
- All 84 features are invariant to scaling and to a DC offset.
- A pure tone produces the expected centroid, peak-to-median ratio and PAPR.

## 3. Models and tuning (`src/ntn/models/classical.py`)
Every model is a `Pipeline(StandardScaler → classifier)`. Hyperparameters were chosen by
**validation** accuracy (train on 28,056 frames, score on 6,048). The 5,896 test frames were
used once, for the final evaluation.

| Model | Grid | Selected |
|---|---|---|
| KNN | k ∈ {3, 5, 7, 11, 15}, distance weighting | k = 7 |
| SVM (RBF) | C ∈ {1, 10, 100}, γ ∈ {scale, 0.01, 0.1} | C = 10, γ = scale |
| Random Forest | 400 trees; max_depth ∈ {None, 16, 24}; min_samples_leaf ∈ {1, 2, 4} | None, 1 |
| XGBoost | hist; max_depth ∈ {4, 6, 8}; learning rate ∈ {0.05, 0.1, 0.2}; ≤ 1500 trees, early stopping (40 rounds) on validation log-loss | depth 6, lr 0.05, 774 trees |

- The SVM grid was searched on a random 8,000-frame subsample of the training set, and the best
  configuration was refit on all 28,056 frames. SVM training time grows roughly quadratically
  with the number of samples.
- XGBoost uses the validation split for both early stopping and model selection.
- The best classical model is chosen by **validation** macro-F1: XGBoost (0.720).

## 4. Results (test set, 5,896 frames)

| Model | Accuracy | Macro-F1 | Acc. SNR ≤ −10 dB | Acc. −8…+4 dB | Acc. ≥ +6 dB | Train (s) | Inference (ms/frame) | Incl. features (ms/frame) |
|---|---|---|---|---|---|---|---|---|
| KNN | 55.8 % | 0.553 | 23.7 % | 55.8 % | 79.9 % | 0.01 | 0.022 | 0.215 |
| SVM | 68.9 % | 0.687 | 35.5 % | 72.9 % | 90.6 % | 10.4 | 0.94 | 1.14 |
| RF | 70.0 % | 0.690 | 36.1 % | 75.4 % | 90.6 % | 11.1 | 0.010 | 0.204 |
| **XGBoost** | **70.9 %** | **0.705** | **36.5 %** | **76.2 %** | **92.2 %** | 21.7 | 0.007 | 0.201 |

"Inference" is classifier time only; "incl. features" adds feature extraction (0.194 ms/frame).

**Accuracy against SNR** (XGBoost): 18.1 % at −20 dB, 50.9 % at −10 dB, 84.7 % at 0 dB,
88.3 % at +10 dB, and 95.4 % at +20 dB. All four models follow the same shape (Fig. 4). The
three strongest models are within about 2 points of each other above −4 dB.

**Per-class F1** (`tables/p3_table_per_class.csv`):

| Class | KNN | SVM | RF | XGBoost |
|---|---|---|---|---|
| C1 Clean | 0.515 | 0.620 | 0.625 | 0.656 |
| C2 Wi-Fi | 0.554 | 0.662 | 0.668 | 0.673 |
| C3 Bluetooth | 0.628 | 0.732 | 0.772 | 0.762 |
| C4 LTE | 0.527 | 0.636 | 0.694 | 0.692 |
| C5 Narrowband | 0.575 | 0.816 | 0.810 | 0.814 |
| C6 Wideband | 0.529 | 0.622 | 0.632 | 0.650 |
| C7 Mixed | 0.185 | 0.448 | 0.356 | 0.424 |
| C8 Strong | 0.910 | 0.958 | 0.963 | 0.973 |

## 5. Figures
| # | File | Content |
|---|---|---|
| 1 | `figures/p3_fig01_feature_distributions.png` | Per-class box plots of the 10 most important features (with frequency ranges for PSD bands) |
| 2 | `figures/p3_fig02_feature_correlation.png` | 84 × 84 correlation matrix, grouped by feature family |
| 3 | `figures/p3_fig03_tsne.png` | t-SNE of standardised test features: SNR ≥ +10 dB and all SNRs |
| 4 | `figures/p3_fig04_accuracy_vs_snr_classical.png` | **Accuracy vs SNR, 4 models** |
| 5 | `figures/p3_fig05_macro_f1_vs_snr_classical.png` | Macro-F1 vs SNR, 4 models |
| 6 | `figures/p3_fig06_confusion_matrices.png` | Normalised confusion matrices, all SNRs |
| 7 | `figures/p3_fig07_best_model_confusion_by_snr.png` | XGBoost confusion at −10, 0, +10 dB |
| 8 | `figures/p3_fig08_feature_importance.png` | RF impurity and XGBoost gain, top 20 |
| 9 | `figures/p3_fig09_per_class_f1_vs_snr.png` | Per-class F1 vs SNR heatmap (XGBoost) |
| 10 | `figures/p3_fig10_hyperparameter_search.png` | KNN k-curve and SVM / RF / XGBoost validation heatmaps |

![Accuracy vs SNR](figures/p3_fig04_accuracy_vs_snr_classical.png)
![Confusion by SNR](figures/p3_fig07_best_model_confusion_by_snr.png)
![Per-class F1](figures/p3_fig09_per_class_f1_vs_snr.png)
![Importance](figures/p3_fig08_feature_importance.png)

## 6. Interpretation
- **Expected SNR trend; no sign of leakage.** At −20 dB accuracy is 18–22 %, only a little
  above chance (12.5 %). The excess comes almost entirely from C8, whose interferer stays far
  above the noise (C8 F1 is 79 % at −20 dB in Fig. 9). Accuracy rises steeply between −14 and
  0 dB and plateaus around 90–95 % from +6 dB. Neither the ~100 %-at-−20 dB pattern of a leak nor
  the ~12.5 %-at-+20 dB pattern of a bug is present.
- **C7 Mixed is the hardest class** (F1 0.36–0.45). In the XGBoost confusion matrix, C7 frames are
  spread over the single-type classes (6–14 % each) and only 36 % are correct. This is inherent:
  Dirichlet power shares often make one source dominant, and then the frame looks like that single
  type.
- **At low SNR, weak interferers collapse into "Clean".** C1 receives 9.8 % of Wi-Fi frames and
  10.9 % of Wideband frames overall. At −10 dB, 34 % of Wi-Fi frames are predicted as Clean
  (Fig. 7). A bursty or partially overlapping interferer at SIR up to +10 dB is buried in noise.
- **C6 Wideband and C2 Wi-Fi are confused** at low and mid SNR. Both are wide (≥ 1.5 MHz) and
  noise-like in the PSD; Wi-Fi differs only through its burstiness, which is lost in noise.
- **C8 is recognisable at every SNR** (F1 0.973). Its SIR of −10 to −20 dB makes the interferer
  dominate the normalised spectrum.
- **Important features** are the log-PSD bands covering the NTN band and its Doppler-shifted
  edges (−0.31 to +0.62 MHz), the spectral kurtosis (intermittent components), the peak-frequency
  spread (hopping and sweeps), spectral entropy and the PSD peak statistics. The cumulants matter
  less, as expected: the task is to identify the *interferer*, not the NTN modulation.
- **Model comparison.** XGBoost, RF and SVM perform almost the same; KNN is about 14 points worse
  overall. KNN suffers from the many correlated spectral features (Fig. 2), which dominate its
  Euclidean distance. XGBoost is also the fastest at inference (0.007 ms/frame without features).

## 7. Issues found and fixed during this phase
1. **Evaluating one SNR level at a time crashed the metrics.** The low/mid/high SNR-band
   accuracies were computed on empty subsets. Empty bands now return NaN, and a test covers this.
2. **Missing heatmap row.** Under pandas 3, converting `max_depth=None` to a string produced a
   missing value, which the pivot dropped. The best RF configuration (unlimited depth) was
   therefore missing from Fig. 10. Labels are now built explicitly.
3. Layout fixes to the confusion-matrix figures (overlapping labels).

## 8. Limitations
- The SVM grid used a training subsample (documented above). The refit on the full training set
  uses the selected C and γ.
- XGBoost early stopping and model selection share the validation split; the test split was not
  involved.
- The features are hand-designed for 1024-sample frames at 5 MSPS. The 32-band PSD vector assumes
  the fixed ±2.5 MHz capture.
- Accuracy is reported per frame. No temporal aggregation across consecutive frames is used,
  although a real monitor could vote over frames.
