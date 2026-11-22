# Phase 4 Report: Deep Learning (CNN, CNN-LSTM) and Six-Model Comparison

All numbers come from `tables/p4_metrics_*.json`, `tables/p4_seeds_*.csv`,
`tables/p4_table_all_models.csv`, `tables/p4_mcnemar.json`, `tables/p4_calibration.json` and
`tables/p4_summary_*.txt`, produced by

```
python scripts/phase4_train_deep.py --seeds 3      # about 32 min on Apple MPS (3 seeds x 2 models)
python scripts/phase4_compare_all.py                # about 10 s
```

The same `splits.json`, the same 5,896 test frames, the same SNR sweep and the same evaluation
code (`ntn.models.evaluate`) are used as in Phase 3.

## 1. Input representation (`src/ntn/models/torch_data.py`)
Each frame goes through:

1. DC removal and unit-power normalisation (the same preprocessing as Phase 3);
2. `torch.stft` with a Hann window, n_fft = 64 and hop = 16, two-sided, no centring, giving
   64 frequency × 61 time bins (78.1 kHz × 3.2 µs);
3. `fftshift` along frequency;
4. 10·log10(|X|² + 1e-10);
5. per-frame standardisation to zero mean and unit standard deviation;
6. zero padding of the time axis to 64.

Inputs are built per batch on the fly, so nothing is cached.
Tests check the shape, the normalisation, scale invariance, and that a +1.25 MHz tone lands in
row 32 + 16.

## 2. Models
| Model | Architecture | Parameters |
|---|---|---|
| CNN | 4 × [Conv 3×3 → BN → ReLU → MaxPool 2×2], 32-64-128-128 channels → global average pool → Dropout 0.4 → Linear(8) | 241,640 |
| CNN-LSTM | 3 × [Conv 3×3 → BN → ReLU → MaxPool 2×1] (frequency only, 64 time steps kept) → per-step Linear 1024→256 → 2-layer BiLSTM (hidden 128) → additive attention pooling → Dropout 0.4 → Linear(8) | 1,164,393 |

The full `torchinfo` summaries are in `tables/p4_summary_cnn.txt` and
`tables/p4_summary_cnn_lstm.txt`.

## 3. Training (`src/ntn/models/train.py`)
- **Optimiser and loss:** AdamW (lr 1e-3, weight decay 1e-4), cross-entropy, batch size 128.
- **Schedule and stopping:** ReduceLROnPlateau (factor 0.5, patience 3) and early stopping on
  validation loss (patience 8, at most 60 epochs). The best checkpoint is restored.
- **Seeds:** three seeds per model (20251117–20251119). Seed 20251117 is the primary model used in
  all comparisons; the other two give the ± std.
- **Device:** chosen automatically (CUDA → MPS → CPU); these runs used Apple MPS.
  - Time per epoch: CNN 8.4 s, CNN-LSTM 23.7 s.
  - The code also runs on CPU only (no GPU required); a CPU-only run is several times slower.

| Model | Epochs run (best epoch), primary seed | Training time | Test accuracy over 3 seeds |
|---|---|---|---|
| CNN | 17 (9) | 143 s | 67.88 ± 1.06 % |
| CNN-LSTM | 20 (12) | 475 s | 70.59 ± 0.40 % |

Both models reach their best validation loss after 8–14 epochs. After that, training loss keeps
falling while validation loss rises (overfitting); early stopping keeps the best checkpoint
(Fig. 4–5).

## 4. Six-model comparison (test set, 5,896 frames)

| Model | Family | Accuracy | Macro-F1 | Acc. ≤ −10 dB | Acc. −8…+4 dB | Acc. ≥ +6 dB | Val macro-F1 | Inference (ms/frame, end to end) | Size | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| KNN | features | 55.8 % | 0.553 | 23.7 % | 55.8 % | 79.9 % | 0.542 | 0.215 | 2.36 M stored values | 8.3 % |
| SVM | features | 68.9 % | 0.687 | 35.5 % | 72.9 % | 90.6 % | 0.691 | 1.15 | 1.58 M SV values | n/a |
| RF | features | 70.0 % | 0.690 | 36.1 % | 75.4 % | 90.6 % | 0.700 | 0.204 | 3.93 M tree nodes | 13.6 % |
| **XGBoost** | features | **70.9 %** | **0.705** | **36.5 %** | 76.2 % | **92.2 %** | **0.720** | 0.201 | 0.53 M tree nodes | **2.6 %** |
| CNN | spectrogram | 68.6 % | 0.680 | 33.1 % | 73.5 % | 91.0 % | 0.677 | 0.096 | 0.24 M parameters | 3.2 % |
| CNN-LSTM | spectrogram | 70.3 % | 0.705 | 35.7 % | **77.0 %** | 90.4 % | 0.703 | 0.278 | 1.16 M parameters | 3.0 % |

- "End to end" inference includes feature extraction (classical models) or the STFT (deep models).
- ECE is the expected calibration error over 15 bins of the top-class confidence. It is not
  available for SVM, which was fitted without probability estimates.
- Model sizes count different things per family and are only an order-of-magnitude comparison.

**Per-SNR accuracy of the deep models:** CNN 22.4 / 44.8 / 84.7 / 88.6 / 91.8 % and CNN-LSTM
24.6 / 51.2 / 86.5 / 91.1 / 87.9 % at −20 / −10 / 0 / +10 / +20 dB.

**Per-class F1 (deep models):**

| Class | CNN | CNN-LSTM |
|---|---|---|
| C1 Clean | 0.655 | 0.591 |
| C2 Wi-Fi | 0.617 | 0.757 |
| C3 Bluetooth | 0.769 | 0.787 |
| C4 LTE | 0.665 | 0.707 |
| C5 Narrowband | 0.677 | 0.652 |
| C6 Wideband | 0.673 | 0.679 |
| C7 Mixed | 0.461 | **0.519** |
| C8 Strong | 0.925 | 0.949 |

### 4.1 McNemar's test (`tables/p4_mcnemar.json`)
The comparison is between the best deep model (CNN-LSTM) and the best classical model (XGBoost),
each chosen by validation macro-F1, on the same 5,896 test frames:

| CNN-LSTM right, XGBoost wrong | CNN-LSTM wrong, XGBoost right | χ² (continuity-corrected) | p-value | Exact binomial p |
|---|---|---|---|---|
| 458 | 495 | 1.36 | 0.244 | 0.244 |

The 0.6-point accuracy difference is **not statistically significant** (p = 0.24 > 0.05). On the 953
frames where exactly one of the two models is right, the split is almost even.

### 4.2 Calibration (`tables/p4_calibration.json`)
The best model over all six by validation macro-F1 is **XGBoost**. On the test set:

| | ECE | Mean confidence | Accuracy |
|---|---|---|---|
| Uncalibrated | 2.60 % | 72.1 % | 70.9 % |
| Temperature-scaled (T = 0.995, fitted on validation NLL) | 2.63 % | 72.2 % | 70.9 % |

XGBoost is already well calibrated; the fitted temperature is essentially 1, so scaling changes
nothing. Its softmax confidence can therefore be reported directly in Phase 5 (for example,
"confidence 95 %"). Both deep models are also reasonably calibrated (ECE 3.0–3.2 %). RF is
under-confident (ECE 13.6 %), which is typical of averaged tree votes.

## 5. Figures
| # | File | Content |
|---|---|---|
| 1 | `figures/p4_fig01_example_inputs.png` | Example 64 × 64 inputs, one per class at +10 dB |
| 2 | `figures/p4_fig02_cnn_architecture.png` | CNN architecture with output shapes |
| 3 | `figures/p4_fig03_cnn_lstm_architecture.png` | CNN-LSTM architecture with output shapes |
| 4 | `figures/p4_fig04_training_curves_cnn.png` | CNN loss and accuracy, train vs validation, 3 seeds |
| 5 | `figures/p4_fig05_training_curves_cnn_lstm.png` | CNN-LSTM training curves, 3 seeds |
| 6 | `figures/p4_fig06_confusion_deep.png` | Confusion matrices: CNN and CNN-LSTM, all SNRs and SNR 0 dB |
| 7 | `figures/p4_fig07_accuracy_vs_snr_all_models.png` | **Accuracy vs SNR, all six models** (±1 std over seeds shaded) |
| 8 | `figures/p4_fig08_macro_f1_vs_snr_all_models.png` | Macro-F1 vs SNR, all six models |
| 9 | `figures/p4_fig09_per_class_f1_vs_snr_best_dl.png` | Per-class F1 vs SNR, CNN-LSTM |
| 10 | `figures/p4_fig10_reliability_diagram.png` | Reliability diagram of XGBoost, raw and temperature-scaled |
| 11 | `figures/p4_fig11_summary_bars.png` | Accuracy, macro-F1, inference time and model size, six models |
| 12 | `figures/p4_fig12_gradcam_cnn.png` | Grad-CAM of the CNN, one example per class |

![Six models](figures/p4_fig07_accuracy_vs_snr_all_models.png)
![Summary](figures/p4_fig11_summary_bars.png)
![Grad-CAM](figures/p4_fig12_gradcam_cnn.png)

## 6. Interpretation
- **Deep learning does not beat the best classical model here; it matches it.** CNN-LSTM and
  XGBoost are statistically tied (McNemar p = 0.24), and the CNN is about 2 points lower. The
  84 hand-crafted features already capture what separates the classes: band occupancy,
  burstiness, hopping and spectral kurtosis. All six curves meet the same ceiling (about 90–95 %
  at high SNR), set by the class definitions, not by model capacity:
  - C7 Mixed frames are often dominated by one source;
  - a weak or off-band interferer at SIR up to +10 dB is barely visible.
- **Temporal modelling helps where it should.** The CNN-LSTM has the best C7 Mixed F1 of all six
  models (0.519, against 0.424 for XGBoost) and the best Wi-Fi F1 of the two deep models (0.757
  against 0.617). Both are classes whose signatures unfold over time (bursts, simultaneous
  sources). It also leads in the −8…+4 dB band (77.0 %).
- **The two networks fail differently.**
  - The CNN tends to call frames "Wi-Fi": 17.6 % of Clean frames are predicted as C2.
  - The CNN-LSTM tends to call frames "Clean": 31.9 % of Narrowband frames and 14.1 % of Wi-Fi
    frames are predicted as C1. Many narrowband tones sit inside the NTN band at SIR up to
    +10 dB, where they are hard to see in a 78 kHz-resolution spectrogram.

  These complementary errors suggest that an ensemble could gain a little (not pursued).
- **Grad-CAM (Fig. 12) shows physically meaningful attention.** The CNN looks at the Bluetooth
  burst, the Wi-Fi packet, the sweep diagonals, the narrowband line and the strong-interferer
  block. For "Clean" it looks at the NTN band itself. For the mixed example (p = 0.25) it
  focuses on only one of the sources, which matches the C7 confusion.
- **Trade-offs.**
  - Accuracy and calibration: XGBoost is the most accurate and best calibrated, with the smallest
    tree model of the three tree/kernel learners.
  - Speed: the CNN is the fastest end to end (0.096 ms/frame including the STFT) and the
    smallest model, at a cost of about 2 points of accuracy.
  - Training cost: the CNN-LSTM costs about 3× the CNN's training time for a 2.7-point gain.

## 7. Choice for Phase 5
**XGBoost** is the identification stage for Phase 5. It has the highest validation macro-F1 over
all six models (0.720), is statistically tied with the best deep model, and is the best
calibrated (ECE 2.6 % without scaling). Its confidence is therefore meaningful in the
characterization report.

## 8. Issues found and fixed during this phase
1. **Segmentation fault when XGBoost and PyTorch share a process** (macOS). PyTorch bundles its
   own OpenMP runtime, and XGBoost links Homebrew's `libomp`. Loading both and running XGBoost
   crashed with exit code 139 (reproduced in isolation: XGBoost alone runs; after `import torch`
   it crashes). The fix keeps them in separate processes:
   - `phase3_train_classical.py` now exports validation/test probabilities and model sizes
     (`--export-only` re-exports them from the saved models without retraining);
   - the comparison script reads only those files.

   The exported probabilities reproduce the stored Phase 3 test predictions exactly (100 %
   agreement for KNN, RF and XGBoost).
2. **Temperature-scaling test expectation.** The fitted T = 1.50 was correct for the synthetic
   test case; the original expectation of 3 was wrong. The test now states the Bayes-optimal value
   it checks.
3. **Mixed-type CSV columns.** Multi-source label columns are now read explicitly as text, which
   removes the pandas mixed-dtype warning.

## 9. Limitations
- The deep models were trained once per seed with fixed hyperparameters from the specification;
  no architecture search was done.
- No data augmentation. The 64×64 spectrogram (78 kHz × 3.2 µs cells) limits narrowband
  resolution; a longer FFT or a raw-IQ branch could help C5. The optional raw-IQ ablation was not
  run.
- Inference times were measured on an Apple M-series CPU/GPU in batches (512 frames). Single-frame
  latency on other hardware will differ.
