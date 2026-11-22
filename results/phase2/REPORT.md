# Phase 2 Report: Eight-Class Labelled Dataset with Ground Truth

The numbers in this report come from `tables/dataset_checks.json`, `tables/dataset_stats.json`
and the `tables/p2_table_*.csv` files, produced by

```
python scripts/phase2_generate_dataset.py [--quick]    # 40,000 frames in 8.9 s on 11 CPU cores
python scripts/phase2_visualize_dataset.py [--quick]
```

The datasheet is in [`DATASET_CARD.md`](DATASET_CARD.md).

## 1. Objective
Build the eight classes C1–C8 by scaling each interferer to a target SIR, add noise at a target
SNR, and save the true SNR, SIR, INR, SINR, severity and class (plus every impairment parameter)
with each frame.

## 2. Method

### 2.1 Interferer models (`src/ntn/interference/`)
Each generator returns `ctx.n` samples with unit mean power over the frame (off periods
included) and a metadata dictionary. All interferers are band-limited to ±2.0 MHz by a Kaiser FIR
(passband 1.9 MHz, ≥ 70 dB rejection from 2.0 MHz). This keeps the |f| > 2 MHz guard bands
noise-only for the Phase 5 noise-floor estimator.

| Type | Model |
|---|---|
| Wi-Fi | 64-point grid, 52 subcarriers, CP = T/4, subcarrier spacing B/52 with B ~ U[1.5, 2.5] MHz; QPSK/16QAM/64QAM; a 2T preamble on every 4th subcarrier (period T/4); 1–2 packets with duty U[0.2, 0.8]; 0.4 µs edge window. Synthesised directly at 5 MSPS by evaluating Σ X_k e^{j2πkΔf τ}, which yields the CP automatically. |
| Bluetooth | GFSK, BT = 0.5, h = 0.32, 1 Msym/s, peak deviation h·Rs/2 = 160 kHz (verified), 99 % bandwidth 0.87 MHz; channels −1.5/−0.5/+0.5/+1.5 MHz; 0 or 1 hop with a 10 µs gap; occupancy U[0.3, 1.0]; 4 µs power ramps. |
| LTE | 128-point FFT at 1.92 MSPS, 72 subcarriers (DC null), CP 10/9 samples, random QPSK/16QAM/64QAM, continuous, `resample_poly(x, 125, 48)`. |
| Narrowband | CW, BPSK at 1–5 kbaud, or FM (Carson bandwidth ≤ 10 kHz), with Wiener phase noise (1–100 Hz linewidth); 80 % placed inside the NTN band. |
| Wideband | Barrage (filtered complex Gaussian noise) or a sawtooth linear sweep (1–3 sweeps per frame), B ~ U[2, 4] MHz. |
| Mixed | 2–3 distinct types, Dirichlet(1) power shares, sum rescaled to unit power. |
| Strong | One of the five types at SIR U[−20, −10] dB. |

**Placement.** With NTN half-bandwidth W and interferer bandwidth B, the centre offset
d = |fc − f_NTN| is drawn by mode:

- co-channel: d ≤ |W − B/2|;
- partial: |W − B/2| < d < W + B/2;
- adjacent: W + B/2 ≤ d ≤ W + B/2 + 0.5 MHz.

Every mode also enforces |fc| + B/2 ≤ 2 MHz. A mode that is infeasible for a given B falls back
to the next one. Realised placements are in `tables/p2_table_interferer_placement.csv`. For
example, Wi-Fi is mostly partial (5,021 sources) or co-channel (3,277), because a 1.5–2.5 MHz
band rarely fits beside the NTN band inside ±2 MHz.

### 2.2 Scaling and truth (`src/ntn/dataset/generator.py`)
For each frame:

1. P_s = mean|s|² of the impaired, noise-free NTN component.
2. i = i_unit·√(P_s/10^(SIR/10)).
3. n = n_unit·√(P_s/10^(SNR/10)), with the sample power of n_unit normalised to exactly 1.
4. rx = s + i + n, and every ratio is measured from the components.

In-band truths use a receiver that tracks the carrier: each component is de-rotated by the true
Doppler/CFO/rate/phase and passed through the RRC matched filter. The signal is read at the true
symbol instants and the noise and interference are averaged over the frame interior, so
SNR_inband = Es/N0. Severity uses `sinr_loss_db = 10·log10(1 + INR_inband)`. The equivalent INR
thresholds computed in code are **−2.33 dB** (Low/Moderate) and **+3.35 dB** (Moderate/High).

### 2.3 Balanced design and splits
Each class has 5,000 frames over 21 SNR levels: 238 per level, and 239 on two levels that rotate
with the class id. The split is stratified by (class, SNR) cell, 70/15/15, with fixed seed
20251117. This gives train 28,056 / val 6,048 / test 5,896 frames.

## 3. Validation (`tables/dataset_checks.json`)
| Check | Result |
|---|---|
| Realised SNR vs target, 40,000 frames | max \|error\| 3.6e-15 dB; 100 % within 0.1 dB |
| Realised SIR vs target, 35,000 interfered frames | max \|error\| 4.0e-15 dB; 100 % within 0.1 dB |
| Class balance | 5,000 per class; 238–239 per (class, SNR) cell |
| Bit-identical regeneration from `seed` | 50/50 random frames |
| NaN / inf in IQ | 0 / 0 |
| Seeds unique | yes |
| C1: `has_interference` False, SIR +inf, INR −inf, P_i = 0, severity Low | all true |
| SIR ranges | C2–C7: −5.00 to +10.00 dB; C8: −20.00 to −10.00 dB |
| Splits | disjoint, cover all frames; per-cell fractions train 0.699–0.702, val 0.151, test 0.147–0.151 |
| In-band SNR − SNR, C1 frames | mean 9.045 dB (theory 10·log10 8 = 9.031 dB), std 0.366 dB |
| Unit tests | 58 pass (16 new for Phase 2) |

## 4. Dataset statistics
| Class | Median in-band INR (dB) | Median SINR loss (dB) | Low / Moderate / High |
|---|---|---|---|
| C1 Clean | — | 0 | 5000 / 0 / 0 |
| C2 Wi-Fi | 0.31 | 3.17 | 2191 / 640 / 2169 |
| C3 Bluetooth | −17.0 | 0.09 | 3658 / 430 / 912 |
| C4 LTE | −8.23 | 0.61 | 3044 / 447 / 1509 |
| C5 Narrowband | 0.13 | 3.08 | 2229 / 566 / 2205 |
| C6 Wideband | −0.12 | 2.95 | 2250 / 680 / 2070 |
| C7 Mixed | −0.26 | 2.88 | 2248 / 714 / 2038 |
| C8 Strong | 13.4 | 13.6 | 1027 / 437 / 3536 |

Overall severity: Low 21,647, Moderate 3,914, High 14,439. The platforms (7,854–8,084 frames
each) and modulations (16QAM 20,172 / QPSK 19,828) are close to uniform. The largest total
frequency offset is 49.4 kHz (LEO Doppler plus CFO).

## 5. Figures
| # | File | Content |
|---|---|---|
| 1 | `figures/p2_fig01_class_gallery_snr10.png` | Class gallery at SNR = +10 dB: envelope (with the true interferer envelope), PSD and spectrogram |
| 2 | `figures/p2_fig02_class_gallery_snr0.png` | The same frames at SNR = 0 dB |
| 3 | `figures/p2_fig03_spectrogram_gallery.png` | Spectrograms of 8 classes × SNR −10/0/+10 dB |
| 4 | `figures/p2_fig04_interferer_psd_components.png` | Separate PSDs of s, i and n per interferer type, with the NTN and interferer bands |
| 5 | `figures/p2_fig05_class_snr_distribution.png` | Frames per class and per (class, SNR) cell |
| 6 | `figures/p2_fig06_sir_inr_distributions.png` | SIR, wideband INR and in-band INR per class, with the C8 gap and severity thresholds |
| 7 | `figures/p2_fig07_channel_distributions.png` | Platform, modulation, frequency-offset and K-factor distributions |
| 8 | `figures/p2_fig08_realized_vs_target.png` | Realised vs target SNR and SIR, with the y = x line |
| 9 | `figures/p2_fig09_severity_per_class.png` | True severity per class (stacked bar) |

![Gallery](figures/p2_fig01_class_gallery_snr10.png)
![Spectrogram gallery](figures/p2_fig03_spectrogram_gallery.png)
![Component PSDs](figures/p2_fig04_interferer_psd_components.png)
![SIR/INR](figures/p2_fig06_sir_inr_distributions.png)
![Severity](figures/p2_fig09_severity_per_class.png)

## 6. Interpretation
- **The class signatures are visible** in the time-frequency plane (Fig. 1, 3): Wi-Fi packets with
  their preamble and DC null, Bluetooth on the 1 MHz grid with hops, LTE as a continuous block,
  narrowband lines, sweep sawtooths and barrage blocks. At −10 dB SNR most signatures are buried,
  except C8, whose wideband INR is much higher than that of the other classes (Fig. 6). This predicts that the Phase 3/4 accuracy curves will
  rise around −10 to 0 dB, and that C8 will be recognised even at low SNR.
- **The SIR class definition is not the same as link impact** (Fig. 6, 9). The matched filter
  strongly rejects adjacent sources, so in-band INR spans tens of dB within one class. Bluetooth
  (mostly off-band on its fixed grid) is 73 % Low severity (3,658 of 5,000), while co-channel
  narrowband tones receive the matched-filter processing gain. This is
  exactly why Phase 5 must estimate in-band INR rather than infer severity from the class alone.

## 7. Issues found and fixed during this phase
1. **GFSK deviation error.** The frequency pulse was scaled by `sps` twice, which gave an
   deviation eight times too large and spread Bluetooth over the whole band, so even off-band
   Bluetooth leaked into the NTN matched filter. After the fix, the peak deviation equals
   h·Rs/2 = 160 kHz (asserted to within 1 Hz by `test_bt_deviation_and_channel_grid`).
2. **Burst splatter.** Gating bursts on and off instantly produced broadband splatter inside the
   NTN band. This was fixed with 4 µs Bluetooth power ramps and a 0.4 µs Wi-Fi packet window, both
   consistent with real transmitters.

## 8. Limitations
See [`DATASET_CARD.md`](DATASET_CARD.md): simulation only, bandwidth-scaled Wi-Fi and
Bluetooth, time-compressed hopping, block fading per frame, and a class defined by SIR rather
than by impact. The `labels.csv` values carry 6 significant digits. Exact values are in the HDF5
file or can be reproduced from the seed.
