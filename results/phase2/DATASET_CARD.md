# Dataset Card: NTN Interference Dataset v1 (`ntn_dataset_v1`)

## Purpose
This dataset supports training and evaluating interference classifiers and estimators for a
non-terrestrial-network (NTN) downlink. Every frame carries exact ground truth: class,
wideband and in-band SNR/SIR/INR/SINR, component powers, every impairment parameter, and a
per-frame seed from which the frame can be reproduced bit-for-bit. This makes it possible to
validate estimates against the truth quantitatively.

## Composition
| Item | Value |
|---|---|
| Frames | 40,000 (8 classes × 5,000) |
| Frame | 1024 complex baseband samples at 5 MSPS (204.8 µs), stored as `complex64` |
| SNR grid | −20 to +20 dB in 2 dB steps (21 levels), 238 or 239 frames per class per level |
| Splits | stratified by (class, SNR): train 28,056 / val 6,048 / test 5,896 |
| Size | `ntn_dataset_v1.h5` 330 MB, `labels.csv` 14 MB |
| Reduced version | `--quick`: 200 frames per class, written to `data/quick/` |

### Classes
| ID | Class | Interference | Wideband SIR |
|---|---|---|---|
| C1 | Clean | none | +∞ |
| C2 | Wi-Fi | bursty OFDM packets, duty 0.2–0.8 | U[−5, +10] dB |
| C3 | Bluetooth | GFSK, 1 MHz hopping grid, 0–1 hop per frame | U[−5, +10] dB |
| C4 | LTE | continuous 1.4 MHz LTE OFDM | U[−5, +10] dB |
| C5 | Narrowband | CW, slow BPSK or narrow FM (≤ 10 kHz) | U[−5, +10] dB |
| C6 | Wideband | barrage noise or linear sweep, 2–4 MHz | U[−5, +10] dB |
| C7 | Mixed | 2–3 distinct types from {Wi-Fi, BT, LTE, NB, WB}, Dirichlet power shares | U[−5, +10] dB |
| C8 | Strong | one type from the five | U[−20, −10] dB |

The 5 dB gap between the C2–C7 and C8 SIR ranges makes the C8 definition unambiguous.

## Generation process
Each frame is produced as follows:

1. Draw the modulation (QPSK or 16QAM) and the platform (LEO, MEO, GEO, HAPS or UAV) uniformly.
2. Generate an RRC-shaped burst (β = 0.35, 8 samples/symbol).
3. Pass it through the NTN channel (timing offset → Doppler/CFO/Doppler rate → Rician fading) to
   get the noise-free signal component `s`, with power P_s.
4. Generate a unit-power interferer for the class and scale it to P_i = P_s / 10^(SIR/10).
5. Generate noise whose sample power is normalised to exactly 1, then scale it to
   P_n = P_s / 10^(SNR/10).
6. Form `rx = s + i + n` and measure every ratio from the components.

Every random draw comes from `numpy.random.default_rng(seed)`, where `seed` is stored with the
frame. The seeds are derived from the global seed with `SeedSequence.spawn`. Code:
`ntn.dataset.generator.generate_frame`.

## Label definitions (`labels.csv`)
| Column(s) | Meaning |
|---|---|
| `frame_id`, `seed` | Row index in the HDF5 file; the frame's private RNG seed |
| `class_id`, `class_name`, `class_key` | 0–7, readable name (e.g. "C2 Wi-Fi"), short key |
| `has_interference` | False only for C1 |
| `modulation`, `platform` | NTN modulation and platform profile |
| `snr_db` / `snr_realized_db` | Target and measured wideband SNR, P_s/P_n over the full 5 MHz |
| `sir_target_db` / `sir_db` | Target and measured wideband SIR, P_s/P_i |
| `inr_db`, `sinr_db` | P_i/P_n and P_s/(P_i+P_n), wideband |
| `*_inband_db` | The same ratios after a carrier-tracking matched filter (see below) |
| `sinr_loss_db` | 10·log10(1 + INR_inband) = SNR_inband − SINR_inband |
| `severity_true` | Low (< 2 dB), Moderate (2–5 dB), High (> 5 dB) SINR loss |
| `p_signal`, `p_interf`, `p_noise`, `p_*_inband` | Linear component powers |
| `n_interferers`, `interferer_types`, `interferer_subtypes` | Number of sources, type keys, subtypes |
| `interf_center_hz`, `interf_bw_hz` | Centre frequency and occupied bandwidth per source |
| `duty_cycle` | Fraction of the frame in which the source transmits |
| `overlap_frac` | Fraction of the NTN occupied band covered by the source's nominal band |
| `interf_placement`, `interf_weights` | co-channel / partial / adjacent / grid (Bluetooth); power share per source |
| `bt_hop_center_hz` | Second Bluetooth channel when a hop occurs, otherwise NaN |
| `doppler_hz`, `doppler_rate_hz_s`, `cfo_hz`, `phase_offset_deg` | Frequency/phase impairments |
| `k_factor_db`, `max_doppler_spread_hz`, `fading_power_db`, `channel_gain_re/im` | Rician fading and the realised mean complex gain |
| `timing_offset_samples`, `timing_int_samples`, `timing_frac_samples` | Total, integer and fractional delay |
| `elevation_deg`, `altitude_m` | Geometry |

Multi-source (C7) values are joined with `;` in source order.

**In-band definition.** Each component is de-rotated by the true Doppler + CFO + rate + phase,
then filtered by the unit-energy RRC matched filter. The signal power is read at the true symbol
instants (the integer and fractional timing offset is known), so it is on the Es scale. The
interference and noise powers are the mean matched-filter output power over the frame interior
(48 samples excluded at each edge). This gives SNR_inband ≈ SNR + 10·log10(8) = Es/N0. Over the
5,000 C1 frames, SNR_inband − SNR has mean 9.045 dB and standard deviation 0.366 dB; the spread is
the realised in-band noise and symbol energy of a 128-symbol frame.

### Infinite-value convention for C1
| Store | `sir_db`, `sir_inband_db`, `sir_target_db` | `inr_db`, `inr_inband_db` |
|---|---|---|
| HDF5 | +inf | −inf |
| CSV | empty (NaN); use `has_interference` | empty (NaN) |

For C1, `sinr_db = snr_db`, `sinr_loss_db = 0` and `severity_true = Low`. Code must filter with
`has_interference` (or `np.isfinite`) before averaging SIR or INR.

## Files
* `data/ntn_dataset_v1.h5`: datasets `iq` (N×1024 complex64), `frame_id`, `seed`, `class_id`,
  `snr_db`, `sir_db`, `inr_db`, `sinr_db`, and the in-band versions plus `sinr_loss_db`
  (float32, with ±inf for C1). Attributes: `config` (the full YAML), `class_names`,
  `c1_convention`.
* `data/labels.csv`: one row per frame, ordered by `frame_id` (6 significant digits).
* `data/splits.json`: `train`, `val`, `test` frame-id lists, the seed and the stratification keys.
  The same split is used in Phases 3, 4 and 5.

## Quality checks (`results/phase2/tables/dataset_checks.json`)
| Check | Result |
|---|---|
| Realised SNR = target | max error 3.6e-15 dB (100 % within 0.1 dB) |
| Realised SIR = target (C2–C8) | max error 4.0e-15 dB (100 % within 0.1 dB) |
| Class balance | exactly 5,000 per class; 238–239 per (class, SNR) cell |
| Regenerating 50 random frames from `seed` | 50/50 bit-identical |
| NaN/inf in IQ | 0 / 0 |
| C1 conventions | all hold |
| Splits | disjoint, cover all frames, per-cell train fraction 0.699–0.702 |

## Intended use
- Training and testing interference classifiers and power/INR/SINR estimators at a known SNR.
- Studying how classification and estimation errors propagate to BER, throughput and severity.
- Teaching and reproducible benchmarking. Any frame can be rebuilt component by component with
  `generate_frame(seed, class_id, snr_db, cfg, return_components=True)`.

## Limitations
- **Simulation only, no hardware capture.** No real RF front-end effects are modelled (IQ
  imbalance, phase noise on the NTN carrier, ADC quantisation, AGC).
- **Bandwidth-scaled emulations.** Wi-Fi uses the 802.11a/g OFDM structure but squeezes its band to
  1.5–2.5 MHz. Bluetooth hop timing is compressed to fit a 204.8 µs frame. All interferers are
  confined to ±2 MHz of a 5 MSPS capture. LTE uses true 1.4 MHz numerology.
- **Block fading.** A single-tap Rician channel varies by about 0.1 dB within a frame (median),
  so fading is effectively per-frame.
- **Class versus impact.** A class is defined by the interferer type and the wideband SIR, not by
  its effect on the link. Adjacent-channel sources are strongly rejected by the matched filter, so
  21 % of C8 (Strong) frames (1,027 of 5,000) have Low true severity and 18 % of C3 frames have High severity.
- The SNR is set per frame from the realised signal power, so fading changes the signal and
  noise powers together, not the SNR itself.
