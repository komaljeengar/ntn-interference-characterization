import numpy as np
import pytest

from ntn.classes import CLASS_KEYS
from ntn.interference.common import SpectrumContext, band_overlap, place_center
from ntn.interference.mixer import GENERATORS, draw_sir_db, generate_interference
from ntn.utils.db import power


@pytest.fixture()
def ctx():
    return SpectrumContext(
        fs=5e6, n=1024, band_limit_hz=2e6, ntn_center_hz=20e3, ntn_half_bw_hz=421875.0
    )


def _out_of_band_fraction(x, fs, limit):
    spec = np.abs(np.fft.fft(x * np.hanning(len(x)))) ** 2
    f = np.fft.fftfreq(len(x), 1 / fs)
    return spec[np.abs(f) > limit + 0.05e6].sum() / spec.sum()


@pytest.mark.parametrize("key", list(GENERATORS))
def test_generator_unit_power_band_limited_and_meta(key, ctx):
    rng = np.random.default_rng(3)
    for _ in range(20):
        x, meta = GENERATORS[key](ctx, rng)
        assert x.shape == (ctx.n,)
        assert np.isfinite(x).all()
        assert abs(power(x) - 1.0) < 1e-9
        assert _out_of_band_fraction(x, ctx.fs, ctx.band_limit_hz) < 1e-4
        for field in ("type", "subtype", "center_hz", "bw_hz", "duty_cycle", "overlap_frac"):
            assert field in meta
        assert abs(meta["center_hz"]) + meta["bw_hz"] / 2 <= ctx.band_limit_hz + 1e-6
        assert 0.0 <= meta["overlap_frac"] <= 1.0


def test_wifi_duty_cycle_range(ctx):
    rng = np.random.default_rng(0)
    duties = [GENERATORS["wifi"](ctx, rng)[1]["duty_cycle"] for _ in range(50)]
    assert 0.19 <= min(duties) and max(duties) <= 0.81


def test_bt_deviation_and_channel_grid(ctx):
    from ntn.interference.bluetooth import CHANNELS_HZ, gfsk

    x = gfsk(20000, np.random.default_rng(1))
    inst = np.diff(np.unwrap(np.angle(x))) * 5e6 / (2 * np.pi)
    assert abs(np.max(np.abs(inst)) - 0.32 * 1e6 / 2) < 1.0  # h Rs / 2 = 160 kHz
    rng = np.random.default_rng(2)
    for _ in range(20):
        meta = GENERATORS["bt"](ctx, rng)[1]
        assert meta["center_hz"] in CHANNELS_HZ


def test_placement_modes(ctx):
    rng = np.random.default_rng(5)
    for bw in (10e3, 1.08e6, 2.0e6):
        for mode in ("co-channel", "partial", "adjacent"):
            for _ in range(30):
                fc, used = place_center(bw, ctx, rng, mode)
                ov = band_overlap(fc, bw, ctx)
                assert abs(fc) + bw / 2 <= ctx.band_limit_hz + 1e-6
                if used == "adjacent":
                    assert ov == 0.0
                if used == "co-channel":
                    assert ov == pytest.approx(min(1.0, bw / (2 * ctx.ntn_half_bw_hz)), abs=1e-9)


def test_mixed_uses_distinct_types(cfg, ctx):
    rng = np.random.default_rng(9)
    for _ in range(30):
        x, meta = generate_interference("mixed", ctx, cfg.interference, rng)
        types = [s["type"] for s in meta["sources"]]
        assert 2 <= len(types) <= 3 and len(set(types)) == len(types)
        assert abs(sum(meta["weights"]) - 1) < 1e-9
        assert abs(power(x) - 1) < 1e-9


def test_sir_ranges(cfg):
    rng = np.random.default_rng(1)
    assert draw_sir_db("clean", cfg.interference, rng) == float("inf")
    strong = [draw_sir_db("strong", cfg.interference, rng) for _ in range(200)]
    other = [draw_sir_db(k, cfg.interference, rng) for k in CLASS_KEYS[1:7] for _ in range(50)]
    assert -20 <= min(strong) and max(strong) <= -10
    assert -5 <= min(other) and max(other) <= 10
