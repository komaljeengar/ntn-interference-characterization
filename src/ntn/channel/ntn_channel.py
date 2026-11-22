"""Composite NTN channel: timing offset -> Doppler/CFO -> Rician fading -> AWGN."""

from __future__ import annotations

from typing import Any

import numpy as np

from ntn.channel.awgn import awgn
from ntn.channel.impairments import PhaseFrequencyOffset, TimingOffset
from ntn.channel.platforms import PLATFORM_NAMES, sample_platform_parameters
from ntn.channel.rician import RicianChannel
from ntn.config import Config
from ntn.utils.db import db10, power

STAGE_NAMES = ("clean", "timing", "doppler_cfo", "rician", "awgn")


class NTNChannel:
    """NTN downlink channel emulator.

    The blocks are applied in the order fixed by the specification:

    1. ``TimingOffset``: integer + fractional delay, then crop to the frame length;
    2. ``PhaseFrequencyOffset``: f0 = Doppler + CFO, Doppler rate, random phase;
    3. ``RicianChannel``: flat (one tap) Rician fading, K and diffuse Doppler
       spread from the platform profile. The line-of-sight Doppler is 0 because
       the bulk platform Doppler is already applied in step 2;
    4. ``awgn``: measured wideband SNR (optional; Phase 2 adds noise separately).

    Parameters
    ----------
    cfg : Config
        Project configuration.
    platform : str, optional
        Fixed platform name; if None, one of LEO/MEO/GEO/HAPS/UAV is drawn per call.
    """

    def __init__(self, cfg: Config, platform: str | None = None) -> None:
        if platform is not None and platform not in cfg.channel.platforms:
            raise ValueError(f"unknown platform {platform!r}")
        self.cfg = cfg
        self.platform = platform

    def sample_parameters(self, rng: np.random.Generator) -> dict[str, Any]:
        """Draw every channel parameter for one frame."""
        name = self.platform or str(rng.choice(PLATFORM_NAMES))
        pcfg = self.cfg.channel.platforms[name]
        params = sample_platform_parameters(pcfg, self.cfg.channel, self.cfg.signal.fc_hz, rng)
        params["timing_int_samples"] = int(
            rng.integers(0, self.cfg.channel.timing_int_max_samples + 1)
        )
        params["timing_frac_samples"] = float(rng.uniform(0.0, 1.0))
        params["timing_offset_samples"] = (
            params["timing_int_samples"] + params["timing_frac_samples"]
        )
        params["phase_offset_deg"] = float(rng.uniform(0.0, 360.0))
        return params

    def __call__(
        self,
        x: np.ndarray,
        ref_index: int,
        rng: np.random.Generator,
        snr_db: float | None = None,
        params: dict[str, Any] | None = None,
        return_stages: bool = False,
        n_out: int | None = None,
    ) -> (
        tuple[np.ndarray, dict[str, Any]] | tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]
    ):
        """Pass a padded clean burst through the channel.

        Parameters
        ----------
        x : ndarray of complex
            Clean padded burst (``NTNBurst.samples``).
        ref_index : int
            Index in ``x`` that becomes output sample 0 when the timing offset is 0
            (normally ``NTNBurst.payload_start``).
        rng : numpy.random.Generator
            Random source for parameter sampling, fading and noise.
        snr_db : float, optional
            Wideband SNR of the AWGN stage; None skips the noise.
        params : dict, optional
            Pre-sampled parameters (from ``sample_parameters``); drawn if None.
        return_stages : bool
            Also return the output after each block (for plotting the chain).
        n_out : int, optional
            Output length in samples; defaults to ``frame_len_samples``. Longer
            outputs are used only for visualisation (long PSD/spectrogram runs).

        Returns
        -------
        y : ndarray of complex
            Frame of ``frame_len_samples`` samples.
        params : dict
            Every applied parameter, including the realised complex channel gain
            (mean over the frame) and the measured SNR.
        stages : dict, optional
            Frames after each stage, keyed by ``STAGE_NAMES``.
        """
        sig = self.cfg.signal
        params = dict(params) if params is not None else self.sample_parameters(rng)
        n_out = sig.frame_len_samples if n_out is None else int(n_out)

        stages: dict[str, np.ndarray] = {}
        if return_stages:
            stages["clean"] = np.asarray(x[ref_index : ref_index + n_out], dtype=complex)

        timing = TimingOffset(params["timing_int_samples"], params["timing_frac_samples"], n_out)
        y = timing(x, ref_index)
        if return_stages:
            stages["timing"] = y.copy()

        pfo = PhaseFrequencyOffset(
            frequency_offset=params["doppler_hz"] + params["cfo_hz"],
            phase_offset=params["phase_offset_deg"],
            sample_rate=sig.fs_hz,
            frequency_rate=params["doppler_rate_hz_s"],
        )
        y = pfo(y)
        if return_stages:
            stages["doppler_cfo"] = y.copy()

        k_lin = 10.0 ** (params["k_factor_db"] / 10.0)
        fading = RicianChannel(
            sample_rate=sig.fs_hz,
            k_factor=k_lin,
            direct_path_doppler_shift=0.0,
            maximum_doppler_shift=params["max_doppler_spread_hz"],
            n_sinusoids=self.cfg.channel.n_sinusoids,
            rng=rng,
        )
        y = fading(y)
        g = fading.last_path_gains[0]
        # Per-sample complex gain (array, not a label): used only by the genie receiver.
        params["gain_trace"] = g
        params["channel_gain_re"] = float(np.mean(g).real)
        params["channel_gain_im"] = float(np.mean(g).imag)
        params["fading_power_db"] = float(db10(np.mean(np.abs(g) ** 2)))
        # Peak-to-peak envelope variation over the frame; small values confirm block fading.
        params["fading_variation_db"] = float(db10(np.max(np.abs(g) ** 2) / np.min(np.abs(g) ** 2)))
        if return_stages:
            stages["rician"] = y.copy()

        if snr_db is not None:
            p_s = power(y)
            y, n = awgn(y, snr_db, measured=True, rng=rng, return_noise=True)
            params["snr_db"] = float(snr_db)
            params["snr_measured_db"] = float(db10(p_s / power(n)))
            if return_stages:
                stages["awgn"] = y.copy()

        if return_stages:
            return y, params, stages
        return y, params
