# Machine-Learning-Assisted Interference Characterization for Non-Terrestrial Networks

A complete, simulation-only Python pipeline that generates an NTN satellite/HAPS/UAV downlink,
injects eight classes of interference with exact ground truth, identifies the interferer with
classical machine learning and deep learning, estimates interference power, INR and SINR, and
maps them to BER, throughput, spectral efficiency and a Low / Moderate / High severity.

```
NTN downlink (QPSK/16QAM + RRC)
  -> NTN channel (Doppler + rate, CFO, Rician fading, timing offset, AWGN)
  -> interference injection (8 classes, target SIR, ground-truth labels)
  -> features / spectrograms -> KNN, SVM, RF, XGBoost, CNN, CNN-LSTM
  -> interference power, INR, SINR (estimated and compared with the truth)
  -> BER, throughput, spectral efficiency -> severity
```

Because the data is simulated, **every frame carries its exact ground truth** (true SNR, SIR, INR,
SINR, class and every impairment parameter), so every estimate is validated quantitatively.

## Installation

Python 3.10 or newer. A GPU is optional; CUDA or Apple MPS is used automatically when available.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

## Quick start

```bash
python scripts/run_all.py --quick     # whole pipeline on 1,600 frames, writes to results_quick/
python -m pytest                      # 78 unit tests
python scripts/demo.py --class wifi --snr 5 --sir 0       # characterize a fresh scenario
python scripts/demo.py --frame-id 8615                    # characterize a test frame
```

## Full run

```bash
python scripts/run_all.py --full      # 40,000 frames, all models, all figures and reports
```

Or run the steps one at a time (add `--quick` to any of them for the small dataset):

| Step | Command | Time (laptop CPU, deep models on Apple MPS) |
|---|---|---|
| Phase 1: signal chain and validation | `python scripts/phase1_signal_chain.py` | about 1 min |
| Phase 2: dataset | `python scripts/phase2_generate_dataset.py` then `python scripts/phase2_visualize_dataset.py` | about 30 s |
| Phase 3: features and classical ML | `python scripts/phase3_extract_features.py` then `python scripts/phase3_train_classical.py` | about 5 min |
| Phase 4: deep learning and comparison | `python scripts/phase4_train_deep.py --seeds 3` then `python scripts/phase4_compare_all.py` | about 35 min (longer on CPU only) |
| Phase 5: characterization and link impact | `python scripts/phase5_characterize.py` then `python scripts/phase5_link_impact.py` | about 4 min |
| Final report | `python scripts/build_final_report.py` | seconds |

Every step runs in its own process. On macOS, XGBoost and PyTorch use different OpenMP runtimes
and cannot share a process.

## Results highlights (test set, 5,896 frames)

| | Result |
|---|---|
| Signal chain | BER of QPSK/16QAM through the full TX/RX chain matches theory; Rician K and Doppler validated |
| Dataset | 40,000 frames, 8 classes × 21 SNR levels; realised SNR/SIR within 4e-15 dB of target; frames reproducible bit-for-bit from their seed |
| Classification | XGBoost 70.9 % (macro-F1 0.705); CNN-LSTM 70.3 % (0.705), statistically tied (McNemar p = 0.24); about 90–95 % above +6 dB |
| Estimation | In-band SINR MAE 1.45 dB (R² 0.956) with the regressor; 4.17 dB with the spectral estimator |
| Link impact | Mean ACM throughput loss 34.8 % (true SINR) vs 35.0 % (estimated); the Gaussian BER model fails for CW and bursty interference |
| Severity | 91.5 % correct (Low / Moderate / High) |

![Accuracy of six models](results/phase4/figures/p4_fig07_accuracy_vs_snr_all_models.png)
![Class gallery](results/phase2/figures/p2_fig01_class_gallery_snr10.png)
![SINR estimation](results/phase5/figures/p5_fig03_sinr_scatter.png)
![BER per interferer type](results/phase5/figures/p5_fig07_ber_vs_sinr_per_type.png)
![Report card](results/phase5/figures/p5_fig16_report_card_c2.png)

Detailed reports: [Phase 1](results/phase1/REPORT.md) · [Phase 2](results/phase2/REPORT.md) and
[dataset card](results/phase2/DATASET_CARD.md) · [Phase 3](results/phase3/REPORT.md) ·
[Phase 4](results/phase4/REPORT.md) · [Phase 5](results/phase5/REPORT.md) ·
[Final report](reports/final_report.md).

## Repository map

```
configs/default.yaml          all parameters (signal, platforms, interference, dataset, severity)
src/ntn/
  config.py                   YAML -> typed dataclasses; NTN_RESULTS_ROOT output override
  signals/                    Gray QPSK/16QAM, RRC filter, burst generator
  channel/                    Doppler geometry, platforms, Rician (sum of sinusoids), CFO/Doppler, timing, AWGN
  interference/               Wi-Fi, Bluetooth, LTE, narrowband, wideband generators; class mixer
  dataset/                    frame generator with exact truth, HDF5/CSV storage, stratified splits
  features/                   preprocessing and 84 features (statistical, cumulants, spectral, time-frequency)
  models/                     classical models, CNN, CNN-LSTM, training loop, evaluation, calibration
  characterization/           noise floor, spectral estimator (A), regressor (B), BER, throughput, DVB-S2 MODCODs, severity, engine
  viz/                        plot style, signal/ML plots, report card
scripts/                      one script per phase step, run_all.py, demo.py, build_final_report.py
tests/                        pytest unit tests
results/phaseN/               figures (PNG 300 dpi + PDF), tables (CSV/MD/JSON), REPORT.md
reports/                      final_report.md and its numbered figures
data/                         dataset, labels, splits, features (not tracked; produced by the scripts)
```

## Limitations

Simulation only (no SDR capture); interferers are bandwidth-scaled emulations inside ±2 MHz of a
5 MSPS capture; block fading per frame; Gaussian BER theory and ideal DVB-S2 thresholds for the link
budget. See the phase reports for details.
