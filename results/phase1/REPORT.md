# Phase 1 Report: Clean NTN Downlink and NTN Channel Emulation

All numbers in this report come from `tables/validation_summary.json`,
`tables/p1_table_platform_doppler.csv` and `tables/p1_table_ber_validation.csv`, produced by

```
python scripts/phase1_signal_chain.py          # full run, 52 s on a laptop CPU
python scripts/phase1_signal_chain.py --quick  # reduced Monte-Carlo sizes, about 15 s
```

## 1. Objective

Build and validate the transmitter and the NTN channel emulator that every later phase relies on:

1. a Gray-coded QPSK/16QAM downlink with root-raised-cosine (RRC) pulse shaping;
2. Python equivalents of MATLAB `comm.RicianChannel`, `comm.PhaseFrequencyOffset` and `awgn`, plus a
   timing-offset block, combined into an NTN channel driven by LEO/MEO/GEO/HAPS/UAV platform profiles;
3. plots of the signal in the time domain, the PSD and the spectrogram, together with validation
   against theory (zero-ISI, AWGN SNR, BER, CFO, Rician statistics, Doppler geometry).

## 2. Signal parameters

| Parameter | Value |
|---|---|
| Sample rate fs | 5 MSPS |
| Samples per symbol | 8, so the symbol rate Rs = 625 ksym/s |
| RRC roll-off β, span | 0.35, 10 symbols (81 taps, unit energy) |
| Occupied bandwidth Rs(1+β) | 843.75 kHz |
| Frame | 1024 samples = 128 symbols = 204.8 µs |
| Modulation | QPSK or 16QAM, Gray-coded, E[\|a\|²] = 1 |
| Carrier for Doppler | 2.0 GHz (S-band) |

**SNR convention.** `snr_db` is the wideband per-sample ratio P_s/P_n over the full 5 MHz.
Because the transmit signal has unit power and the matched filter has unit energy,
Es/N0 = SNR + 10·log10(sps) = SNR + 9.03 dB.

## 3. MATLAB to Python mapping

| MATLAB | This project |
|---|---|
| `rcosdesign(beta, span, sps, 'sqrt')` | `ntn.signals.rrc.rrc_taps(beta, span, sps)` |
| `pskmod` / `qammod` (Gray, unit average power) | `ntn.signals.modulation.map_bits(bits, scheme)` and `demap` |
| `comm.RicianChannel(SampleRate, PathDelays, AveragePathGains, KFactor, DirectPathDopplerShift, MaximumDopplerShift)` | `ntn.channel.rician.RicianChannel(sample_rate, path_delays, average_path_gains, k_factor, direct_path_doppler_shift, maximum_doppler_shift)`; diffuse part by the Zheng–Xiao sum of sinusoids, LOS with its own Doppler, flat or TDL |
| `comm.PhaseFrequencyOffset(FrequencyOffset, PhaseOffset, SampleRate)` | `ntn.channel.impairments.PhaseFrequencyOffset(frequency_offset, phase_offset, sample_rate, frequency_rate)`; the extra `frequency_rate` term models the Doppler rate |
| `awgn(x, snr, 'measured')` | `ntn.channel.awgn.awgn(x, snr_db, measured=True, rng=...)` |
| `pwelch`, `spectrogram`, `stft` | `scipy.signal.welch`, `scipy.signal.spectrogram`, `scipy.signal.stft` |
| `berawgn` | `ntn.characterization.ber.ber_theory(value_db, scheme)` |

## 4. Method

**Transmitter** (`ntn.signals`). Random bits are mapped with Gray coding. For QPSK,
a = ((1−2b₀) + j(1−2b₁))/√2. For 16QAM, each axis uses Gray 4-PAM {00→−3, 01→−1, 11→+1, 10→+3}
scaled by 1/√10. The symbols are upsampled by 8 and filtered by the unit-energy RRC, and the output
is scaled by √sps to unit power. Extra guard symbols are added on both sides so that cropping
after the timing offset removes all filter transients.

**Channel** (`ntn.channel.NTNChannel`). The blocks are applied in the fixed order
timing → Doppler/CFO → Rician → AWGN:

1. *Timing offset*: integer delay U{0…31} samples plus fractional delay U[0,1), applied as an
   FFT-domain delay X(f)·e^(−j2πfτ), then cropped to 1024 samples.
2. *Doppler/CFO*: y[n] = x[n]·exp(j(2π(f₀t + ½ṙt²) + φ)), with f₀ = Doppler + CFO, ṙ the Doppler
   rate, and the CFO drawn from U[−2, +2] ppm × fc (at most 4 kHz).
3. *Rician fading*: one tap, with K drawn from the platform range and the diffuse Doppler spread
   f_d from U[5, 200] Hz. The LOS Doppler inside the fading block is zero because the bulk platform
   Doppler is already applied in step 2.
4. *AWGN*: noise added at the measured wideband SNR.

**Doppler geometry** (`ntn.channel.doppler`). For an overhead pass of a circular orbit, the
Earth-centre angle is ψ = arccos(R_E cos ε / R_s) − ε. The range rate is
ḋ = R_s R_E ω sin ψ / d = v (R_E/R_s) cos ε, which is exactly the specified closed form
f_D = (v·fc/c)(R_E/(R_E+h))cos ε. The Doppler rate is −(fc/c)·d̈ with
d̈ = (R_s R_E ω² cos ψ − ḋ²)/d. For aerial platforms, f_D uses the drift speed and the rate comes
from a bounded acceleration. GEO has only a ±5 Hz residual.

## 5. Platform profiles

| Platform | Altitude | Speed | Max \|f_D\| at ε = 10° | Max \|f_D\| at horizon | Max \|rate\| | K (dB) |
|---|---|---|---|---|---|---|
| LEO | 600 km | 7562 m/s | 45.40 kHz | 46.1 kHz | 581 Hz/s (zenith) | 5 to 15 |
| MEO | 10,000 km | 4934 m/s | 12.62 kHz | 12.81 kHz | 6.32 Hz/s (zenith) | 8 to 15 |
| GEO | 35,786 km | 0 | 5 Hz (residual) | 5 Hz | 0 | 10 to 20 |
| HAPS | 20 km | ≤ 30 m/s | 196.5 Hz | 199.5 Hz | 0.67 Hz/s | 3 to 12 |
| UAV | 0.1 to 1 km | ≤ 30 m/s | 197.1 Hz | 200.1 Hz | 13.3 Hz/s | 0 to 10 |

The computed values agree with the targets in the specification (LEO up to about ±46 kHz with a
rate up to about 600 Hz/s, MEO about ±13 kHz, HAPS/UAV ≤ 200 Hz).

## 6. Validation results

| Test | Criterion | Result | Status |
|---|---|---|---|
| RRC cascade is a Nyquist pulse | max \|RC(kTs)\|, k≠0, < 1e-3 | 6.8e-4 with the filter untruncated to 32 symbols | pass |
| RRC at the configured 10-symbol span | truncation ISI power < −40 dB | max \|RC(kTs)\| = 5.8e-3, ISI power −41.1 dB | pass (see §8) |
| AWGN measured SNR, 2000 trials × 5 SNRs | \|mean error\| < 0.1 dB | worst mean error 0.008 dB; per-frame std 0.135 dB (χ² prediction 0.136 dB) | pass |
| AWGN with exact noise power | error < 0.1 dB | 3.6e-15 dB | pass |
| CFO tone, 5 offsets from −46 to +46 kHz | peak within one FFT bin (76.3 Hz) | max error 32.7 Hz | pass |
| Rician K estimate (moments, 4×10⁶ samples) | within ±1 dB | K = 0 → 0.27 dB, 5 → 5.09 dB, 10 → 10.03 dB | pass |
| Rician envelope histogram vs theoretical PDF | total-variation distance | 0.0046, 0.0049, 0.0055 | pass |
| Doppler: geometry vs closed form | relative error | 9.6e-16 | pass |
| Doppler/CFO draws, 2000 per platform | within analytic bounds | all 5 platforms within bounds; max \|CFO\| 3999 Hz ≤ 4000 Hz | pass |
| BER, full TX/RX chain vs exact theory | theory inside the 95 % CI | 23 of 24 points with ≥100 errors (95.8 %); max relative deviation 6.2 % | pass |

**BER detail** (`tables/p1_table_ber_validation.csv`). Each point ran until 1000 errors or
2×10⁷ bits. Example: QPSK at Eb/N0 = 8 dB gives 1.846e-4 simulated against 1.909e-4 theory, and
16QAM at 13 dB gives 2.395e-5 against 2.423e-5. The single point outside its 95 % CI
(16QAM, 7 dB, +2.5 %) is consistent with the expected 1-in-20 rate. QPSK at 12–14 dB produced no
errors in 2×10⁷ bits, which is consistent with a theoretical BER below 1e-8. 16QAM between 9 and
12 dB sits 2.5–6 % above theory. This is the expected effect of the −41 dB residual truncation ISI
of the 10-symbol RRC.

**Block fading.** Across 300 frames per platform, the median peak-to-peak change in fading power
within one 204.8 µs frame is 0.06–0.13 dB. The largest observed change is 3.6 dB (LEO), which
happens only when a frame falls in a deep fade. Since f_d·T_frame ≤ 200 × 204.8e-6 = 0.04 cycles,
the channel is physically close to block fading within a frame.

## 7. Figures

| # | File | Content |
|---|---|---|
| 1 | `figures/p1_fig01_system_block_diagram.png` | Full five-phase pipeline |
| 2 | `figures/p1_fig02_rrc_response.png` | RRC impulse and frequency response; raised-cosine cascade with symbol instants |
| 3 | `figures/p1_fig03_clean_constellations.png` | QPSK/16QAM transmitted symbols with Gray labels, and after the matched filter (EVM 0.87 % / 0.93 %, from truncation ISI) |
| 4 | `figures/p1_fig04_eye_diagram.png` | Eye diagrams after the matched filter (I and Q, both schemes) |
| 5 | `figures/p1_fig05_impairment_chain_grid.png` | Impairment chain: clean → timing → Doppler/CFO → Rician → AWGN; time, PSD, spectrogram, constellation |
| 6 | `figures/p1_fig06_final_impaired_signal.png` | Headline: final impaired 16QAM LEO frame, I/Q and envelope |
| 7 | `figures/p1_fig07_psd_vs_snr.png` | Welch PSD at SNR = 0/10/20 dB with occupied band and theoretical noise floors |
| 8 | `figures/p1_fig08_spectrogram_leo_20ms.png` | 20 ms LEO spectrogram plus per-frame received power (fading) |
| 9 | `figures/p1_fig09_doppler_vs_elevation.png` | Doppler shift and Doppler rate vs elevation for all platforms |
| 10 | `figures/p1_fig10_rician_fading.png` | Fading envelope for K = 0/5/10 dB; histogram vs Rician PDF |
| 11 | `figures/p1_fig11_ber_validation.png` | Simulated vs theoretical BER, QPSK and 16QAM |
| 12 | `figures/p1_fig12_constellation_degradation.png` | One 16QAM frame at SNR 20/10/0 dB, without and with an uncompensated 500 Hz CFO |

![Impairment chain](figures/p1_fig05_impairment_chain_grid.png)
![Final impaired signal](figures/p1_fig06_final_impaired_signal.png)
![PSD vs SNR](figures/p1_fig07_psd_vs_snr.png)
![LEO spectrogram](figures/p1_fig08_spectrogram_leo_20ms.png)
![Doppler](figures/p1_fig09_doppler_vs_elevation.png)
![Rician](figures/p1_fig10_rician_fading.png)
![BER](figures/p1_fig11_ber_validation.png)

## 8. Interpretation

- **The chain reproduces textbook theory.** The BER, the AWGN SNR, the Rician statistics and the
  CFO all match their analytic references. This is the precondition for Phase 5, which maps
  estimated SINR to BER using these same formulas.
- **Impairment visibility.** In Fig. 5 the 3.4-sample timing offset, sampled at the
  integer-corrected instants, leaves a 0.4-sample residual that blurs the clusters slightly. The
  41.4 kHz Doppler + CFO rotates the constellation 8.5 times per frame and turns it into a ring.
  Fading scales and rotates the ring, and AWGN spreads it. A 41 kHz shift is small next to the
  5 MHz span (Fig. 7–8), so it is hard to see in the PSD but dominant in the constellation.
- **PSD noise floors** match P_n/fs for every SNR (Fig. 7). This confirms the noise power
  scaling and validates the guard-band noise-floor idea planned for Phase 5.
- **A PSD pitfall was found and fixed.** By default, SciPy's `welch` and `spectrogram` remove the
  mean of each segment (`detrend='constant'`). For complex baseband this creates a false notch at
  0 Hz. The project calls them with `detrend=False`, and a unit test guards against regression.

## 9. Limitations

- RRC truncation at 10 symbols leaves −41 dB of ISI, so the strict "< 1e-3 at symbol instants"
  criterion is met only for spans of about 24 symbols or more (span 32: 6.8e-4). The span is a fixed
  project parameter and was kept.
- The Doppler model uses an overhead circular-orbit pass on a spherical, non-rotating Earth.
  Elevation is drawn uniformly rather than from a pass-time distribution.
- The fading is single-tap (flat). The TDL mode exists but is not used, because the 5 MHz band and
  the NTN delay spreads give practically flat channels for LOS-dominated links.
- The Rician validation runs at a 10 kHz sample rate with f_d = 100 Hz. The process depends only
  on f_d·t, so this gives many coherence times at low cost.
