from ntn.config import load_config


def test_default_config_values():
    cfg = load_config()
    assert cfg.signal.fs_hz == 5e6
    assert cfg.signal.sps == 8
    assert cfg.signal.symbol_rate_hz == 625e3
    assert abs(cfg.signal.occupied_bw_hz - 843.75e3) < 1e-6
    assert cfg.signal.frame_symbols == 128
    assert len(cfg.dataset.snr_grid_db) == 21
    assert cfg.dataset.snr_grid_db[0] == -20 and cfg.dataset.snr_grid_db[-1] == 20
    assert set(cfg.channel.platforms) == {"LEO", "MEO", "GEO", "HAPS", "UAV"}
