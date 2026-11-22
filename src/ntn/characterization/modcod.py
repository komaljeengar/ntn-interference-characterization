"""DVB-S2 MODCODs for adaptive coding and modulation (ACM).

Ideal required Es/N0 (AWGN, normal FECFRAME of 64800 bits, quasi-error-free operation) and
spectral efficiency eta (information bits per symbol, including pilots-off framing) as listed
in ETSI EN 302 307-1, Table 13.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (MODCOD, required Es/N0 dB, spectral efficiency bit/symbol)
DVB_S2_TABLE: tuple[tuple[str, float, float], ...] = (
    ("QPSK 1/4", -2.35, 0.490),
    ("QPSK 1/3", -1.24, 0.656),
    ("QPSK 2/5", -0.30, 0.789),
    ("QPSK 1/2", 1.00, 0.989),
    ("QPSK 3/5", 2.23, 1.188),
    ("QPSK 2/3", 3.10, 1.322),
    ("QPSK 3/4", 4.03, 1.487),
    ("QPSK 4/5", 4.68, 1.587),
    ("QPSK 5/6", 5.18, 1.655),
    ("QPSK 8/9", 6.20, 1.766),
    ("QPSK 9/10", 6.42, 1.789),
    ("8PSK 3/5", 5.50, 1.780),
    ("8PSK 2/3", 6.62, 1.981),
    ("8PSK 3/4", 7.91, 2.228),
    ("8PSK 5/6", 9.35, 2.479),
    ("8PSK 8/9", 10.69, 2.646),
    ("8PSK 9/10", 10.98, 2.679),
    ("16APSK 2/3", 8.97, 2.637),
    ("16APSK 3/4", 10.21, 2.967),
    ("16APSK 4/5", 11.03, 3.166),
    ("16APSK 5/6", 11.61, 3.300),
    ("16APSK 8/9", 12.89, 3.523),
    ("16APSK 9/10", 13.13, 3.567),
    ("32APSK 3/4", 12.73, 3.703),
    ("32APSK 4/5", 13.64, 3.952),
    ("32APSK 5/6", 14.28, 4.120),
    ("32APSK 8/9", 15.69, 4.398),
    ("32APSK 9/10", 16.05, 4.453),
)


def modcod_table() -> pd.DataFrame:
    return pd.DataFrame(DVB_S2_TABLE, columns=["modcod", "esn0_req_db", "eta"])


def select_modcod(esn0_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Highest-efficiency MODCOD whose required Es/N0 <= the given Es/N0 (vectorised).

    Returns the MODCOD names ("outage" below -2.35 dB) and their spectral efficiency (0 in outage).
    Note that the efficiency is not monotonic in the threshold order (e.g. QPSK 9/10 at 6.42 dB
    gives 1.789 bit/symbol, more than 8PSK 3/5 at 5.50 dB), so the maximum eta over all eligible
    MODCODs is taken.
    """
    tab = modcod_table()
    esn0 = np.atleast_1d(np.asarray(esn0_db, dtype=float))
    ok = tab.esn0_req_db.to_numpy()[None, :] <= esn0[:, None]
    eta = np.where(ok, tab.eta.to_numpy()[None, :], -1.0)
    best = eta.argmax(axis=1)
    has = ok.any(axis=1)
    names = np.where(has, tab.modcod.to_numpy()[best], "outage")
    return names, np.where(has, tab.eta.to_numpy()[best], 0.0)
