# Phase 5 Report: Interference Characterization, Link Impact and Severity

All numbers come from the files in `tables/`, produced by

```
python scripts/phase5_characterize.py    # identification + estimation vs truth, about 2 min
python scripts/phase5_link_impact.py     # BER / throughput / SE / severity, about 1.5 min
python scripts/demo.py --frame-id 8615   # live demonstration (or --class wifi --snr 5 --sir 0)
```

Everything is evaluated on the 5,896-frame **test split** of Phase 2. The validation split is used
only to tune the Estimator A thresholds and to choose the primary estimator.

## 1. Pipeline
| Step | Implementation |
|---|---|
| 1. Identification | XGBoost on the 84 Phase 3 features (best model of Phase 4: val macro-F1 0.720, ECE 2.6 %). Outputs the class, confidence and top-3. Test accuracy 70.9 %. |
| 2. Noise floor | Mean Welch PSD over the guard bins \|f\| ≥ 2.1 MHz (unbiased for white noise). Alternative: 10 % quantile of spectrogram cells / −ln(0.9), the χ²₂ bias correction. |
| 3. Signal power | Least-squares fit of the RRC power template \|H(f − f̂)\|² to unmasked in-band bins, with f̂ from a ±60 kHz grid search. |
| 4. Interference power | Positive PSD excess over S·T + N0 on a class-dependent mask: peaks (narrowband), time-frequency cells (Wi-Fi, Bluetooth), contiguous band (LTE, wideband), union (mixed), high threshold (strong). Plus an interpolated co-channel background. 3 refinement iterations. |
| 5. INR / SIR / SINR | Wideband and in-band. In-band means matched-filter weighted: S_ib = sps·S, N_ib = N0·fs, I_ib = Σ I(f)\|H(f − f̂)\|² df, with \|H\|² = sps·RC. |
| 6. Link impact | BER theory with Es/N0 = SINR_ib; uncoded throughput Rs·log2M·(1 − PER), L = 1024; DVB-S2 ACM; Shannon and ACM spectral efficiency; losses vs the interference-free baseline (SINR = SNR_ib). |
| 7. Severity | loss = 10·log10(1 + INR_ib) → Low < 2 dB ≤ Moderate ≤ 5 dB < High. Equivalent INR thresholds: −2.33 dB and +3.35 dB. |

**Estimator A** is the class-aware spectral estimator in `characterization/power_estimation.py`.
Its detection thresholds were tuned on a 1,200-frame validation subsample:
- band/peak excess threshold 1 + 3σ_w, where σ_w = 1/√K_eff is the Welch relative spread;
- spectrogram-cell threshold 5 × model;
- strong-class threshold 1 + 8σ_w.

**Estimator B** is the data-driven regressor in `characterization/ml_estimator.py`:
- one XGBoost regressor per target (in-band INR clipped at −30 dB, in-band SINR, in-band SNR, and
  the interference share 10·log10(P_I/P_total), clipped at −40 dB);
- inputs are the 84 features plus the 8 class probabilities;
- training uses out-of-fold (5-fold) class probabilities on the train split, so the regressor sees
  probabilities of test-time quality; early stopping on validation.

**Primary estimator:** B, which has the lower validation in-band SINR MAE (1.46 dB vs 3.95 dB for
A; `tables/p5_primary_estimator.json`). B feeds the link-impact and severity stages. A also
provides the noise floor, fitted template and interference mask shown on the report cards.

## 2. Estimation accuracy against ground truth (`tables/p5_table_estimation_summary.csv`)

| Quantity | Estimator | MAE (dB) | RMSE (dB) | Bias (dB) | R² | Within ±1 dB | Within ±3 dB |
|---|---|---|---|---|---|---|---|
| I power (C2–C8, 5,159 frames) | A, predicted class | 3.33 | 7.15 | −1.83 | 0.155 | 56.5 % | 76.3 % |
| | A, oracle class | 3.27 | 7.03 | −1.73 | 0.183 | 56.6 % | 76.9 % |
| | A, class-agnostic | 2.87 | 6.14 | −1.36 | 0.375 | 58.1 % | 77.6 % |
| | **B** | **1.92** | **3.51** | −1.22 | **0.796** | 58.9 % | **80.4 %** |
| In-band INR (all frames, −30 dB floor) | A, predicted class | 6.69 | 10.9 | −1.72 | 0.665 | 37.8 % | 56.1 % |
| | A, oracle class | 6.26 | 10.4 | −1.81 | 0.698 | 39.1 % | 57.6 % |
| | A, class-agnostic | 8.02 | 12.6 | +0.30 | 0.554 | 32.7 % | 51.2 % |
| | **B** | **4.09** | **6.17** | +0.19 | **0.893** | 28.4 % | 57.4 % |
| In-band SINR (all frames) | A, predicted class | 4.17 | 9.52 | −1.48 | 0.093 | 38.6 % | 69.5 % |
| | A, oracle class | 4.11 | 9.43 | −1.46 | 0.109 | 38.9 % | 69.9 % |
| | A, class-agnostic | 4.60 | 10.7 | −2.20 | −0.136 | 34.1 % | 66.5 % |
| | **B** | **1.45** | **2.09** | +0.01 | **0.956** | **48.7 %** | **89.0 %** |

**In-band SINR MAE per class (dB):**

| Class | A, predicted | A, oracle | A, agnostic | B |
|---|---|---|---|---|
| C1 Clean | 2.27 | 1.94 | 3.37 | 1.19 |
| C2 Wi-Fi | 3.53 | 3.41 | 3.58 | 1.36 |
| C3 Bluetooth | 6.84 | 6.83 | 8.16 | 1.23 |
| C4 LTE | 4.02 | 3.86 | 4.01 | 1.47 |
| C5 Narrowband | 2.74 | 2.73 | 3.28 | 1.57 |
| C6 Wideband | 2.54 | 2.34 | 2.43 | 1.09 |
| C7 Mixed | 4.40 | 4.84 | 4.59 | 1.82 |
| C8 Strong | 6.97 | 6.94 | 7.39 | 1.89 |

**In-band SINR MAE per SNR group (B):** 1.91 dB at −20…−14 dB, 1.45 dB at −12…−6, 1.11 dB at
−4…+2, 1.23 dB at +4…+10, and 1.54 dB at +12…+20.

## 3. Value of classification (Fig. 6, 15)
- **For SINR and INR, the class-aware estimator beats the class-agnostic one.**
  - SINR MAE: 4.17 dB (predicted class) and 4.11 dB (oracle class) against 4.60 dB (agnostic).
  - INR MAE: 6.69 and 6.26 dB against 8.02 dB.
  - The largest gains are for Clean, where the agnostic mask raises false alarms (INR MAE 12.4 dB
    against 1.75 dB), and for Bluetooth and narrowband.
- **For wideband interference power, the generic mask is better** (MAE 2.87 dB against 3.33 dB).
  For LTE and wideband, the contiguous-band strategy discards weak edge bins that the generic mask
  keeps. This is an honest negative result for the class-specific band strategy.
- **The oracle class adds little over the predicted class** (SINR 4.11 vs 4.17 dB). Most
  misclassifications are between classes that share a mask strategy, or happen at low SNR where
  every strategy is equally limited.
- **Misclassification does propagate.** Estimator A's SINR MAE is 3.78 dB on the 4,181 correctly
  classified test frames and 5.11 dB on the 1,715 misclassified ones (Fig. 15).
- **Estimator B uses the class probabilities as soft inputs**, which avoids the hard
  mask-selection step, and is the most accurate for every class.

## 4. Link impact (`tables/p5_table_link_impact.csv`, `tables/p5_link_summary.json`)

### 4.1 BER: Gaussian theory vs measured (genie receiver)
The genie-aided receiver regenerates each frame from its seed and uses perfect knowledge of the
carrier rotation, the integer and fractional timing, and the per-sample fading gain. On clean
frames it reproduces theory, for example 16QAM:

| In-band SINR | Measured BER | Theory |
|---|---|---|
| 15 dB | 4.98e-3 | 4.52e-3 |
| 17 dB | 7.5e-4 | 5.7e-4 |
| 21–29 dB | 0 errors in 3.5–4.7e5 bits per bin | ≈ 0 |

All 5,896 test frames together carry 2.07 Mbit.

The dedicated Monte-Carlo sweep (`tables/p5_ber_sweep.csv`) used 253,000 frames at SNR +25 dB
with SIR swept from −10 to +20 dB, giving 231 SINR points with ≥ 1e5 bits each (Fig. 7). It shows
**where the Gaussian approximation breaks down**:
- **CW tone (bounded interference).** At low SINR the BER is *higher* than Gaussian: 16QAM at
  7 dB gives 0.186 against 0.120. At high SINR it collapses: 16QAM at 13 dB gives 1.3e-5 (5 errors
  in 388,832 bits) against 1.7e-2, and QPSK has 0 errors from 7 dB, where theory gives 1.2e-2. A
  constant-envelope tone smaller than the decision distance can never cause an error, so the
  Gaussian model is very pessimistic there.
- **Narrowband BPSK/FM** behave similarly (16QAM at 13 dB: 1.2e-4 against 1.6e-2).
- **Bursty and hopping interferers.** Errors cluster in the bursts, where the instantaneous SINR
  is far below the frame average, so the Gaussian model is optimistic at high SINR. Bluetooth
  16QAM at 19 dB gives 1.7e-3 against 2.4e-5.
- **LTE and wideband** follow the Gaussian curve down to about 1e-3, as expected for noise-like
  OFDM or barrage interference. LTE 16QAM shows a residual 2–4e-4 tail at 19–25 dB. The likely
  cause is impulsive splatter at the OFDM symbol boundaries of adjacent LTE carriers (observed,
  not proven).

### 4.2 Throughput and spectral efficiency
- **Mean ACM throughput loss vs the interference-free link:** 34.8 % with the true SINR and 35.0 %
  with the estimated SINR. Mean absolute difference per frame: 7.6 percentage points. The selected
  MODCOD matches the true-SINR MODCOD on 56.0 % of frames (adjacent MODCODs are under 1 dB apart).
- **Mean Shannon spectral-efficiency loss:** 29.9 % (true) against 29.9 % (estimated).
- **At SNR +4…+10 dB, ACM throughput loss by class:**

  | Class | True SINR | Estimated SINR |
  |---|---|---|
  | Clean | 0 % | 2.2 % |
  | Wi-Fi | 49.9 % | 50.0 % |
  | Bluetooth | 14.5 % | 16.9 % |
  | LTE | 30.7 % | 32.3 % |
  | Narrowband | 51.4 % | 50.8 % |
  | Wideband | 43.2 % | 43.5 % |
  | Mixed | 42.1 % | 39.8 % |
  | Strong | 84.1 % | 84.3 % |

- Uncoded throughput collapses much earlier than ACM because PER = 1 − (1 − BER)^1024 (Fig. 9).
  This motivates ACM, which keeps 0.49 bit/symbol down to an SINR of −2.35 dB (Fig. 11).

## 5. Severity (`tables/p5_table_severity.csv`, Fig. 13–14)

| Estimator | Accuracy | Macro-F1 |
|---|---|---|
| **B (primary)** | **91.5 %** | **0.832** |
| A, predicted class | 87.2 % | 0.771 |

Confusion matrix for B (rows: true severity; columns: estimated Low / Moderate / High):

| True | Low | Moderate | High |
|---|---|---|---|
| Low | 3,088 | 85 | 10 |
| Moderate | 170 | 349 | 77 |
| High | 24 | 133 | 1,960 |

Errors concentrate in the narrow Moderate band. Moderate covers only 5.7 dB of INR (−2.33 to
+3.35 dB), comparable to the INR estimation error, so 29 % of truly Moderate frames are called Low
and 13 % High. Low → High and High → Low errors are rare (10 and 24 frames). Per class, B's
severity accuracy ranges from 84.4 % (C7 Mixed) to 98.9 % (C1 Clean), with C8 Strong at 94.8 %.
The estimated severity mix tracks the true mix in every class (Fig. 13). This includes C8, where
21 % of frames are truly Low because the strong interferer is adjacent and rejected by the matched
filter.

## 6. Characterization report and demonstration
- `tables/p5_characterization_results.csv` holds the full output for every test frame next to the
  ground truth: class, confidence, top-3, every estimator variant, BER, MODCOD, throughput and SE
  (true and estimated), severity and genie bit counts.
- `characterization/engine.py` provides `Characterizer.characterize(iq)` → `CharacterizationResult`
  (all quantities and the processing time, about 10 ms per frame including feature extraction).
- `scripts/demo.py` prints the report next to the truth and saves a report card. Example
  (`--class wifi --snr 5 --sir 0`): detected Wi-Fi at 98.6 % confidence; in-band INR 11.3 dB
  (truth 9.5); SINR 3.8 dB (truth 4.5); severity High (truth High).
- The optional Streamlit app was not implemented.

## 7. Figures
| # | File | Content |
|---|---|---|
| 1 | `figures/p5_fig01_interference_power_scatter.png` | Estimated vs true interference power (A and B) |
| 2 | `figures/p5_fig02_inr_scatter.png` | Estimated vs true in-band INR |
| 3 | `figures/p5_fig03_sinr_scatter.png` | Estimated vs true in-band SINR |
| 4 | `figures/p5_fig04_error_vs_snr_per_class.png` | INR and SINR error vs SNR, per class (A) |
| 5 | `figures/p5_fig05_error_cdf.png` | Error CDFs: A (predicted / oracle / agnostic) vs B |
| 6 | `figures/p5_fig06_mae_per_class_by_estimator.png` | MAE per class for each estimator variant |
| 7 | `figures/p5_fig07_ber_vs_sinr_per_type.png` | **BER vs SINR: theory vs measured per interferer type** |
| 8 | `figures/p5_fig08_ber_vs_snr_per_class.png` | BER vs SNR per class (true / estimated SINR, measured) |
| 9 | `figures/p5_fig09_throughput_vs_snr_per_class.png` | **Throughput vs SNR per class** (ACM, uncoded, baseline) |
| 10 | `figures/p5_fig10_throughput_loss_heatmap.png` | ACM throughput-loss heatmap (class × SNR) |
| 11 | `figures/p5_fig11_spectral_efficiency_vs_sinr.png` | Shannon vs DVB-S2 ACM with operating points |
| 12 | `figures/p5_fig12_se_loss_heatmap.png` | Spectral-efficiency-loss heatmap |
| 13 | `figures/p5_fig13_severity_distribution.png` | **Severity per class, estimated vs true** |
| 14 | `figures/p5_fig14_severity_confusion.png` | **Severity confusion matrices (B and A)** |
| 15 | `figures/p5_fig15_error_propagation.png` | SINR error when the class is correct vs misclassified |
| 16 | `figures/p5_fig16_report_card_c1..c8.png` | Report cards, one test frame per class |
| 17 | `figures/p5_fig17_pipeline_example.png` | End-to-end pipeline with example values |

![SINR](figures/p5_fig03_sinr_scatter.png)
![BER](figures/p5_fig07_ber_vs_sinr_per_type.png)
![Severity](figures/p5_fig14_severity_confusion.png)
![Report card](figures/p5_fig16_report_card_c2.png)

## 8. Issues found and fixed during this phase
1. **Co-channel absorption in Estimator A.** In the first version, the least-squares signal fit
   absorbed in-band interference, so INR was underestimated by 14–22 dB even for clearly detected
   interferers. Two physical constraints fixed this:
   - a robust low-quantile start for S (interference only adds power);
   - a co-channel background interpolated from the excess just outside the band. It is accepted
     only when it does not exceed the measured PSD; otherwise hopping Bluetooth and far side-lobes
     of strong sources wrongly removed the signal and collapsed S.
2. **Genie receiver error floor.** Dividing by the frame-mean fading gain left a residual phase
   drift (low K, 200 Hz Doppler spread), which produced a false 1e-5…1e-4 BER floor on clean
   frames. The receiver now uses the per-sample gain, and clean 16QAM at 25 dB gives 0 errors in
   185,600 bits. The gain trace is not stored in the labels, and the dataset still reproduces
   bit-identically.
3. **Too few bits per BER point.** The sweep was enlarged until every type reaches ≥ 1e5 bits per
   plotted point (narrowband 3× more frames, because CW is one third of narrowband frames).
4. **Spectral-efficiency staircase plotted the MODCOD names instead of η.** Two return values were
   unpacked in the wrong order. Fixed.
5. **Crash when XGBoost and PyTorch share a process** (seen in the full test run). Estimator B now
   imports XGBoost lazily, and Phase 5 never imports PyTorch.

## 9. Limitations
- **Estimator A has heavy tails** (SINR RMSE 9.5 dB). Under strong co-channel interference the NTN
  signal lies 15–20 dB below the interferer, and the Welch PSD fluctuation (σ_w ≈ 27 %) is larger
  than the signal itself, so no spectral method can resolve it reliably. At high SNR, Bluetooth
  INR is overestimated by about 10 dB (median) because the time-frequency mask picks up structure
  at the NTN band edges.
- **Estimator B is trained on the same simulator** as the test data. Its accuracy reflects the
  simulated distribution; a real capture would need retraining or domain adaptation.
- **BER theory assumes Gaussian interference.** Section 4.1 quantifies where this fails. Link
  quantities are frame-level averages, not packet-level measurements.
- **Throughput uses the uncoded PER model or ideal DVB-S2 thresholds** (AWGN, normal FECFRAME;
  ETSI EN 302 307-1 Table 13 values, in `modcod.py`). Implementation margins and
  MODCOD switching delay are not modelled.
