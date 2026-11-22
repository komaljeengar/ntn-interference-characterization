# Machine-Learning-Assisted Interference Characterization for Non-Terrestrial Networks

*Final report. Simulation-only study in Python. Every number in this report is read from the result
files under `results/` by `scripts/build_final_report.py`.*

## 1. Introduction

Non-terrestrial networks (NTN) — satellites in low, medium and geostationary orbit, high-altitude
platform stations (HAPS) and unmanned aerial vehicles (UAV) — are being integrated into 5G and are a
pillar of 6G, extending coverage to oceans, deserts, disaster areas and aircraft. Their downlinks
arrive at the ground with very little margin: long path loss, Doppler shifts of tens of kHz and
fading make them sensitive to any additional power in the band. At the same time, the bands near
NTN carriers are shared with dense terrestrial systems (Wi-Fi, Bluetooth, LTE) and are exposed to
narrowband spurs and intentional wideband jamming.

A receiver that can **sense** its radio environment — recognise which interferer is present,
quantify how strong it is after the receive filter, and translate that into bit error rate,
throughput and a severity level — can react: switch to a more robust modulation and coding scheme,
notch a narrowband tone, hand over, or report the event. This project builds and validates such an
intelligent RF-sensing chain end to end, combining classical signal processing with machine
learning and deep learning.

The work is entirely simulated. This is a deliberate strength: every frame carries its exact ground
truth (true SNR, SIR, INR, SINR, class and every impairment parameter), so each estimate produced by
the chain can be **quantitatively validated** against the truth, which a hardware capture cannot do.

## 2. Problem statement, objectives, scope and limitations

**Problem.** Given one received NTN downlink frame of 1024 complex baseband samples
at 5 MSPS (204.8 µs), identify the interference
type, estimate the interference power, INR and SINR, and predict the impact on the link and its
severity.

**Objectives.**
1. Generate a realistic QPSK/16QAM NTN downlink with RRC pulse shaping and NTN channel
   impairments (Doppler and Doppler rate, carrier frequency offset, Rician fading, timing offset,
   AWGN) and validate it against theory.
2. Build an eight-class labelled dataset (clean, Wi-Fi, Bluetooth, LTE, narrowband, wideband, mixed,
   strong interference) with exact ground truth.
3. Classify the interference with classical machine learning (KNN, SVM, Random Forest, XGBoost) on
   hand-crafted features, and with deep learning (CNN, CNN-LSTM) on spectrograms, on the same split.
4. Estimate interference power, INR and SINR and compare them with the truth.
5. Map the estimates to BER, throughput, spectral efficiency and a Low/Moderate/High severity.

**Scope and limitations.** Simulation only; no hardware (no SDR capture). Interferers are
**bandwidth-scaled emulations** inside ±2 MHz of a 5 MSPS capture (Wi-Fi structure with 1.5–2.5 MHz
bandwidth; Bluetooth hop timing compressed to a 204.8 µs frame; LTE uses the true 1.4 MHz
numerology). The fading is single-tap and effectively **block fading per frame**. The classes are
defined by interferer type and wideband SIR, not by link impact. Link-level quantities use Gaussian
BER theory, an uncoded packet model and ideal DVB-S2 thresholds.

## 3. Theoretical background

**Complex baseband.** The RF signal s(t) = Re{x(t) e^(j2πf_c t)} is represented by its complex
envelope x(t) = I(t) + jQ(t), sampled at f_s = 5 MSPS. All processing is on IQ samples.

**Root-raised-cosine (RRC) pulse shaping.** With roll-off β = 0.35 and 8 samples per
symbol, the symbol rate is R_s = 625 ksym/s and the occupied bandwidth
R_s(1+β) = 843.75 kHz. The cascade of the transmit and receive (matched) RRC
filters is a raised cosine, which has zero inter-symbol interference at the symbol instants; the
matched filter also maximises the SNR at those instants, so the in-band SNR equals E_s/N_0 =
SNR + 10·log10(sps) = SNR + 9.03 dB.

**Doppler.** For a platform at altitude h moving with speed v, seen at elevation ε,
f_D = (v f_c / c)·(R_E/(R_E+h))·cos ε (overhead circular pass); the Doppler rate follows from the
range acceleration. Table 1 lists the platforms used.

*Table 1. NTN platform profiles (f_c = 2.0 GHz; one platform is drawn per frame).*

| Platform | Altitude (km) | Speed (m/s) | Max Doppler at 10 deg | Max Doppler rate (Hz/s) | Rician K (dB) |
|---|---|---|---|---|---|
| LEO | 600 | 7562 | 45.40 kHz | 581 | 5 to 15 |
| MEO | 10000 | 4934 | 12.62 kHz | 6.32 | 8 to 15 |
| GEO | 35786 | 0 | 5 Hz | 0 | 10 to 20 |
| HAPS | 20 | 30 | 196 Hz | 0.667 | 3 to 12 |
| UAV | 1 | 30 | 197 Hz | 13.3 | 0 to 10 |

**Rician fading.** The channel gain is a fixed line-of-sight component plus a diffuse Rayleigh
component, with K the ratio of their powers; NTN links are line-of-sight dominated (K of a few to
20 dB). The diffuse part is synthesised with the Zheng–Xiao sum-of-sinusoids model; over one frame
(f_d·T ≤ 0.04 cycles) the fading is essentially constant.

**Interference types.** Bursty OFDM (Wi-Fi), frequency-hopping GFSK (Bluetooth), continuous OFDM
(LTE), narrowband tones and slow modulations, wideband barrage noise and swept jammers, mixtures of
several sources, and strong interference at SIR −20 to −10 dB.

**Severity.** SINR loss = 10·log10(1 + INR_inband): < 2 dB Low, 2–5 dB Moderate, > 5 dB High,
equivalent to in-band INR thresholds of -2.33 dB and 3.35 dB.

**Machine learning.** Classical classifiers operate on statistical, higher-order-cumulant, spectral
and time-frequency features; the CNN learns spatial patterns of the spectrogram and the CNN-LSTM
additionally models how the spectrum evolves over time inside a frame. XGBoost (gradient-boosted
trees) and regressors of the same family are also used for estimation.

## 4. System architecture

![Fig. 1](figures/fig01_system_block_diagram.png)

*Fig. 1. End-to-end processing pipeline.*

The chain has five stages (Fig. 1): signal and channel generation,
labelled interference injection, feature/spectrogram front end and classification, power/INR/SINR
estimation, and link impact plus severity. Python equivalents of the MATLAB tools were implemented:
`rcosdesign` → `rrc_taps`, `pskmod/qammod` → `map_bits`/`demap`, `comm.RicianChannel` →
`RicianChannel`, `comm.PhaseFrequencyOffset` → `PhaseFrequencyOffset` (with a Doppler-rate term),
`awgn` → `awgn`, `pwelch/spectrogram` → `scipy.signal`, `berawgn` → `ber_theory`.

## 5. Phase 1 — NTN downlink and channel emulation

The transmitter maps Gray-coded bits to unit-energy QPSK/16QAM symbols and applies the RRC filter;
the channel applies timing offset → Doppler/CFO/Doppler rate → Rician fading → AWGN.

**Validation** (`results/phase1/tables/validation_summary.json`):
* AWGN: the mean measured SNR error over 2,000 trials per SNR is at most 0.008 dB.
* BER through the full chain matches theory for QPSK and 16QAM: the theory value lies inside the 95 %
  confidence interval for 95.8 % of the points with ≥ 100
  errors; maximum relative deviation 6.2 % (Fig. 9).
* Rician K estimate (moment method): 0.27, 5.09
  and 10.03 dB for K = 0, 5, 10 dB (Fig. 8).
* Doppler: LEO up to 45.4 kHz with a rate up to 581 Hz/s;
  MEO up to 12.6 kHz (Fig. 3).
* The 10-symbol RRC leaves a truncation ISI of -41.1 dB
  (peak 5.8e-03); the untruncated design reaches
  6.8e-04, confirming the zero-ISI property (Fig. 2).


![Fig. 2](figures/fig02_rrc_response.png)

*Fig. 2. RRC impulse and frequency response; raised-cosine cascade with zero-ISI instants.*

![Fig. 3](figures/fig03_doppler_vs_elevation.png)

*Fig. 3. Doppler shift and Doppler rate against elevation for the five platforms.*

![Fig. 4](figures/fig04_impairment_chain_grid.png)

*Fig. 4. Impairment chain for one LEO frame: timing, Doppler/CFO, Rician fading, AWGN.*

![Fig. 5](figures/fig05_final_impaired_signal.png)

*Fig. 5. Final impaired NTN frame (I/Q and envelope).*

![Fig. 6](figures/fig06_psd_vs_snr.png)

*Fig. 6. Welch PSD of the impaired signal at SNR 0, 10 and 20 dB.*

![Fig. 7](figures/fig07_spectrogram_leo_20ms.png)

*Fig. 7. Spectrogram of a 20 ms LEO burst and the per-frame Rician fading.*

![Fig. 8](figures/fig08_rician_fading.png)

*Fig. 8. Rician envelope for K = 0, 5, 10 dB against the theoretical PDF.*

![Fig. 9](figures/fig09_ber_validation.png)

*Fig. 9. Simulated vs theoretical BER of the full TX/RX chain in AWGN.*

## 6. Phase 2 — Eight-class dataset with exact ground truth

Each interferer is synthesised at unit power and scaled to the target SIR relative to the measured NTN
signal power; noise is scaled to the target SNR. 40,000 frames were produced
(5,000 per class, 238–239 per
class and SNR level over −20…+20 dB). Realised SNR and SIR equal their targets to within
4.0e-15 dB, 50/50
randomly chosen frames are reproduced bit-identically from their stored seed, and the stratified
train/val/test split (28,056 / 6,048 /
5,896) is reused by all later phases.

*Table 2. Dataset summary per class.*

| Class | Frames | Median in-band INR (dB) | Median SINR loss (dB) | High severity (%) |
|---|---|---|---|---|
| C1 Clean | 5000 | n/a | 0.00 | 0.00 |
| C2 Wi-Fi | 5000 | 0.31 | 3.17 | 43.38 |
| C3 Bluetooth | 5000 | -16.95 | 0.09 | 18.24 |
| C4 LTE | 5000 | -8.23 | 0.61 | 30.18 |
| C5 Narrowband | 5000 | 0.13 | 3.08 | 44.10 |
| C6 Wideband | 5000 | -0.12 | 2.95 | 41.40 |
| C7 Mixed | 5000 | -0.26 | 2.88 | 40.76 |
| C8 Strong | 5000 | 13.36 | 13.56 | 70.72 |

The class is not the same as the impact: the matched filter strongly rejects adjacent interferers,
so a "strong" interferer can still be Low severity and a narrowband tone inside the band can be High
(Fig. 13, Fig. 14).


![Fig. 10](figures/fig10_class_gallery_snr10.png)

*Fig. 10. Class gallery at SNR +10 dB: envelope, PSD and spectrogram of C1-C8.*

![Fig. 11](figures/fig11_spectrogram_gallery.png)

*Fig. 11. Spectrograms of the eight classes at SNR -10, 0 and +10 dB.*

![Fig. 12](figures/fig12_interferer_psd_components.png)

*Fig. 12. Separate PSDs of NTN signal, interference and noise for each interferer type.*

![Fig. 13](figures/fig13_sir_inr_distributions.png)

*Fig. 13. SIR, wideband INR and in-band INR distributions per class.*

![Fig. 14](figures/fig14_severity_per_class.png)

*Fig. 14. True severity distribution per class.*

## 7. Phase 3 — Features and classical classifiers

84 features are extracted per frame after DC removal and power normalisation
(0.19 ms/frame): statistics of the envelope and I/Q, normalised
cumulants, spectral shape (including a 32-band log-PSD) and time-frequency descriptors (burstiness,
duty, hopping indicator, spectral kurtosis). Hyperparameters were tuned on the validation split.


![Fig. 15](figures/fig15_feature_importance.png)

*Fig. 15. Top-20 feature importances (Random Forest and XGBoost).*

![Fig. 16](figures/fig16_accuracy_vs_snr_classical.png)

*Fig. 16. Accuracy vs SNR of the classical models.*

![Fig. 17](figures/fig17_best_model_confusion_by_snr.png)

*Fig. 17. XGBoost confusion matrices at SNR -10, 0 and +10 dB.*

## 8. Phase 4 — Deep learning and six-model comparison

The CNN (four conv blocks) and the CNN-LSTM (frequency-only pooling, bidirectional LSTM with
attention over 64 time steps) operate on 64 × 64 log-spectrograms computed on the fly, trained with
AdamW and early stopping, three seeds each (CNN 67.88 ± 1.06 %,
CNN-LSTM 70.59 ± 0.40 % test accuracy).

*Table 3. All six classifiers on the same test set (ECE: expected calibration error).*

| Model | Input | Accuracy | Macro-F1 | Acc. <= -10 dB | Acc. -8..+4 dB | Acc. >= +6 dB | Inference (ms/frame) | ECE |
|---|---|---|---|---|---|---|---|---|
| KNN | classical (84 features) | 55.8 % | 0.553 | 23.7 % | 55.8 % | 79.9 % | 0.215 | 8.3 % |
| SVM | classical (84 features) | 68.9 % | 0.687 | 35.5 % | 72.9 % | 90.6 % | 1.147 | n/a |
| RF | classical (84 features) | 70.0 % | 0.690 | 36.1 % | 75.4 % | 90.6 % | 0.204 | 13.6 % |
| XGBoost | classical (84 features) | 70.9 % | 0.705 | 36.5 % | 76.2 % | 92.2 % | 0.201 | 2.6 % |
| CNN | deep (64x64 spectrogram) | 68.6 % | 0.680 | 33.1 % | 73.5 % | 91.0 % | 0.096 | 3.2 % |
| CNN-LSTM | deep (64x64 spectrogram) | 70.3 % | 0.705 | 35.6 % | 77.0 % | 90.4 % | 0.278 | 3.0 % |

The best model by validation macro-F1 is **XGBoost** (test accuracy
70.9 %, macro-F1 0.705). McNemar's test between the best deep model
(CNN-LSTM) and the best classical model (XGBoost) gives p = 0.244
(458 vs 495 discordant frames): the difference is
not statistically significant. The selected model is well
calibrated (ECE 2.60 %, temperature 0.995).


![Fig. 18](figures/fig18_example_inputs.png)

*Fig. 18. Spectrogram inputs of the deep models, one per class.*

![Fig. 19](figures/fig19_cnn_lstm_architecture.png)

*Fig. 19. CNN-LSTM architecture.*

![Fig. 20](figures/fig20_accuracy_vs_snr_all_models.png)

*Fig. 20. Accuracy vs SNR of all six classifiers on the same test set.*

![Fig. 21](figures/fig21_summary_bars.png)

*Fig. 21. Six-model summary: accuracy, macro-F1, inference time and model size.*

![Fig. 22](figures/fig22_reliability_diagram.png)

*Fig. 22. Reliability diagram of the selected classifier (XGBoost).*

![Fig. 23](figures/fig23_gradcam_cnn.png)

*Fig. 23. Grad-CAM of the CNN, one example per class.*

## 9. Phase 5 — Characterization, link impact and severity

**Estimator A** (class-aware spectral) estimates the noise floor from the noise-only guard bands,
fits the known RRC power template to the NTN band and integrates the interference excess on a
class-specific mask, weighting it by the matched-filter response for the in-band values.
**Estimator B** (data-driven) regresses the in-band INR, SINR, SNR and interference share from the
features and class probabilities. B was selected on the validation split
(SINR MAE 1.46 dB vs 3.95 dB).

*Table 4. Estimation accuracy against ground truth (test set).*

| Quantity | Estimator | MAE (dB) | RMSE (dB) | Bias (dB) | R2 | Within 3 dB |
|---|---|---|---|---|---|---|
| Interference power (C2-C8) | A, predicted class | 3.33 | 7.15 | -1.83 | 0.155 | 76.3 % |
| Interference power (C2-C8) | A, oracle class | 3.27 | 7.03 | -1.73 | 0.183 | 76.9 % |
| Interference power (C2-C8) | A, class-agnostic | 2.87 | 6.14 | -1.36 | 0.375 | 77.6 % |
| Interference power (C2-C8) | B, regressor | 1.92 | 3.51 | -1.22 | 0.796 | 80.4 % |
| In-band INR | A, predicted class | 6.69 | 10.93 | -1.72 | 0.665 | 56.1 % |
| In-band INR | A, oracle class | 6.26 | 10.38 | -1.81 | 0.698 | 57.6 % |
| In-band INR | A, class-agnostic | 8.02 | 12.61 | +0.30 | 0.554 | 51.2 % |
| In-band INR | B, regressor | 4.09 | 6.17 | +0.19 | 0.893 | 57.4 % |
| In-band SINR | A, predicted class | 4.17 | 9.52 | -1.48 | 0.093 | 69.5 % |
| In-band SINR | A, oracle class | 4.11 | 9.43 | -1.46 | 0.109 | 69.9 % |
| In-band SINR | A, class-agnostic | 4.60 | 10.65 | -2.20 | -0.136 | 66.5 % |
| In-band SINR | B, regressor | 1.45 | 2.09 | +0.01 | 0.956 | 89.0 % |

**Link impact.** The genie-aided receiver reproduces theory on clean frames. The Monte-Carlo sweep
(253,000 frames, 231 points with ≥ 10^5 bits) shows where the Gaussian
approximation fails (Fig. 26): a CW tone is bounded interference, so 16QAM at 13 dB in-band SINR measures
1.3e-05 (5 errors in 388,832 bits) against 1.7e-02 predicted; bursty hopping Bluetooth concentrates errors in its bursts, so 16QAM at 19 dB measures
1.7e-03 against 2.4e-05 predicted; LTE and wideband interference behave close to Gaussian. With DVB-S2 adaptive coding and
modulation the mean throughput loss caused by interference is 34.8 %
(true SINR) and 35.0 % (estimated SINR); the Shannon spectral-efficiency
loss is 29.9 % (true) and 29.9 % (estimated).

**Severity.** With Estimator B the severity is correct for 91.5 % of test frames
(macro-F1 0.832); with Estimator A, 87.2 %. Errors are
almost all between neighbouring levels around the narrow Moderate band.


![Fig. 24](figures/fig24_sinr_scatter.png)

*Fig. 24. Estimated vs true in-band SINR for Estimators A and B.*

![Fig. 25](figures/fig25_mae_per_class_by_estimator.png)

*Fig. 25. Estimation MAE per class for each estimator variant.*

![Fig. 26](figures/fig26_ber_vs_sinr_per_type.png)

*Fig. 26. Measured (genie) BER vs Gaussian theory per interferer type.*

![Fig. 27](figures/fig27_throughput_vs_snr_per_class.png)

*Fig. 27. Throughput vs SNR per class (ACM, uncoded, interference-free baseline).*

![Fig. 28](figures/fig28_spectral_efficiency_vs_sinr.png)

*Fig. 28. Shannon vs DVB-S2 ACM spectral efficiency with dataset operating points.*

![Fig. 29](figures/fig29_severity_confusion.png)

*Fig. 29. Severity confusion matrices.*

![Fig. 30](figures/fig30_report_card_c2.png)

*Fig. 30. Characterization report card for a Wi-Fi test frame.*

![Fig. 31](figures/fig31_pipeline_example.png)

*Fig. 31. End-to-end pipeline with example values.*

## 10. Results summary

* **Signal chain:** validated against theory (BER, SNR, Rician statistics, Doppler geometry).
* **Dataset:** 40,000 frames, exact ground truth, bit-identical regeneration.
* **Classification:** best XGBoost 70.9 % overall; all six models
  reach their plateau of about 90–95 % above +6 dB and approach chance at −20 dB. Deep models match,
  but do not significantly beat, the best feature-based model.
* **Estimation:** in-band SINR MAE 1.45 dB (B) and 4.17 dB (A); in-band INR MAE
  4.09 dB (B) and 6.69 dB (A).
* **Link impact and severity:** estimated and true throughput losses agree on average; severity
  accuracy 91.5 %.

## 11. Conclusion and future work

The project delivers a complete, validated, simulation-based interference-characterization chain
for NTN downlinks. Because the data is simulated with exact ground truth, every stage is measured
quantitatively rather than judged by eye. The main lessons are that (i) the interference type can be
recognised reliably above about 0 dB SNR, with mixed interference the hardest case; (ii) a learned
estimator that uses the class probabilities as soft information estimates the in-band SINR far more
accurately than a hand-designed spectral estimator, which is limited under strong co-channel
interference; and (iii) the Gaussian interference model used in link budgets is pessimistic for
narrowband tones and optimistic for bursty interferers.

Future work: real captures with an SDR (for example PlutoSDR) and domain adaptation; more
interferer types and multi-label classification of mixtures; real-time and embedded deployment;
closing the loop with mitigation (notch filtering of narrowband interference, ACM adaptation driven
by the estimated SINR); multi-tap channels and multi-frame tracking.

## 12. References

1. 3GPP TR 38.811, "Study on New Radio (NR) to support non-terrestrial networks (Release 15)," 3rd Generation Partnership Project.
2. 3GPP TR 38.821, "Solutions for NR to support non-terrestrial networks (NTN) (Release 16)," 3rd Generation Partnership Project.
3. ETSI EN 302 307-1, "Digital Video Broadcasting (DVB); Second generation framing structure, channel coding and modulation systems for Broadcasting, Interactive Services, News Gathering and other broadband satellite applications; Part 1: DVB-S2," European Telecommunications Standards Institute.
4. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.
5. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in Proc. 22nd ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining, pp. 785-794, 2016.
6. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," in Advances in Neural Information Processing Systems 32 (NeurIPS), pp. 8024-8035, 2019.
7. Y. R. Zheng and C. Xiao, "Simulation models with correct statistical properties for Rayleigh fading channels," IEEE Transactions on Communications, vol. 51, no. 6, pp. 920-928, 2003.
8. L. J. Greenstein, D. G. Michelson and V. Erceg, "Moment-method estimation of the Ricean K-factor," IEEE Communications Letters, vol. 3, no. 6, pp. 175-176, 1999.
9. P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms," IEEE Transactions on Audio and Electroacoustics, vol. 15, no. 2, pp. 70-73, 1967.
10. A. Swami and B. M. Sadler, "Hierarchical digital modulation classification using cumulants," IEEE Transactions on Communications, vol. 48, no. 3, pp. 416-429, 2000.
11. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in Proc. 34th Int. Conf. on Machine Learning (ICML), PMLR 70, pp. 1321-1330, 2017.
12. R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra, "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," in Proc. IEEE Int. Conf. on Computer Vision (ICCV), pp. 618-626, 2017.

## Appendix: list of figures

* Fig. 1: End-to-end processing pipeline. (`figures/fig01_system_block_diagram.png`)
* Fig. 2: RRC impulse and frequency response; raised-cosine cascade with zero-ISI instants. (`figures/fig02_rrc_response.png`)
* Fig. 3: Doppler shift and Doppler rate against elevation for the five platforms. (`figures/fig03_doppler_vs_elevation.png`)
* Fig. 4: Impairment chain for one LEO frame: timing, Doppler/CFO, Rician fading, AWGN. (`figures/fig04_impairment_chain_grid.png`)
* Fig. 5: Final impaired NTN frame (I/Q and envelope). (`figures/fig05_final_impaired_signal.png`)
* Fig. 6: Welch PSD of the impaired signal at SNR 0, 10 and 20 dB. (`figures/fig06_psd_vs_snr.png`)
* Fig. 7: Spectrogram of a 20 ms LEO burst and the per-frame Rician fading. (`figures/fig07_spectrogram_leo_20ms.png`)
* Fig. 8: Rician envelope for K = 0, 5, 10 dB against the theoretical PDF. (`figures/fig08_rician_fading.png`)
* Fig. 9: Simulated vs theoretical BER of the full TX/RX chain in AWGN. (`figures/fig09_ber_validation.png`)
* Fig. 10: Class gallery at SNR +10 dB: envelope, PSD and spectrogram of C1-C8. (`figures/fig10_class_gallery_snr10.png`)
* Fig. 11: Spectrograms of the eight classes at SNR -10, 0 and +10 dB. (`figures/fig11_spectrogram_gallery.png`)
* Fig. 12: Separate PSDs of NTN signal, interference and noise for each interferer type. (`figures/fig12_interferer_psd_components.png`)
* Fig. 13: SIR, wideband INR and in-band INR distributions per class. (`figures/fig13_sir_inr_distributions.png`)
* Fig. 14: True severity distribution per class. (`figures/fig14_severity_per_class.png`)
* Fig. 15: Top-20 feature importances (Random Forest and XGBoost). (`figures/fig15_feature_importance.png`)
* Fig. 16: Accuracy vs SNR of the classical models. (`figures/fig16_accuracy_vs_snr_classical.png`)
* Fig. 17: XGBoost confusion matrices at SNR -10, 0 and +10 dB. (`figures/fig17_best_model_confusion_by_snr.png`)
* Fig. 18: Spectrogram inputs of the deep models, one per class. (`figures/fig18_example_inputs.png`)
* Fig. 19: CNN-LSTM architecture. (`figures/fig19_cnn_lstm_architecture.png`)
* Fig. 20: Accuracy vs SNR of all six classifiers on the same test set. (`figures/fig20_accuracy_vs_snr_all_models.png`)
* Fig. 21: Six-model summary: accuracy, macro-F1, inference time and model size. (`figures/fig21_summary_bars.png`)
* Fig. 22: Reliability diagram of the selected classifier (XGBoost). (`figures/fig22_reliability_diagram.png`)
* Fig. 23: Grad-CAM of the CNN, one example per class. (`figures/fig23_gradcam_cnn.png`)
* Fig. 24: Estimated vs true in-band SINR for Estimators A and B. (`figures/fig24_sinr_scatter.png`)
* Fig. 25: Estimation MAE per class for each estimator variant. (`figures/fig25_mae_per_class_by_estimator.png`)
* Fig. 26: Measured (genie) BER vs Gaussian theory per interferer type. (`figures/fig26_ber_vs_sinr_per_type.png`)
* Fig. 27: Throughput vs SNR per class (ACM, uncoded, interference-free baseline). (`figures/fig27_throughput_vs_snr_per_class.png`)
* Fig. 28: Shannon vs DVB-S2 ACM spectral efficiency with dataset operating points. (`figures/fig28_spectral_efficiency_vs_sinr.png`)
* Fig. 29: Severity confusion matrices. (`figures/fig29_severity_confusion.png`)
* Fig. 30: Characterization report card for a Wi-Fi test frame. (`figures/fig30_report_card_c2.png`)
* Fig. 31: End-to-end pipeline with example values. (`figures/fig31_pipeline_example.png`)
