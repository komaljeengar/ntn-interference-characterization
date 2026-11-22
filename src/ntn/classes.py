"""Interference class definitions shared by every phase."""

from __future__ import annotations

CLASS_KEYS: tuple[str, ...] = ("clean", "wifi", "bt", "lte", "nb", "wb", "mixed", "strong")
CLASS_LABELS: dict[int, str] = {
    0: "C1 Clean",
    1: "C2 Wi-Fi",
    2: "C3 Bluetooth",
    3: "C4 LTE",
    4: "C5 Narrowband",
    5: "C6 Wideband",
    6: "C7 Mixed",
    7: "C8 Strong",
}
INTERFERER_TYPES: tuple[str, ...] = ("wifi", "bt", "lte", "nb", "wb")
TYPE_LABELS: dict[str, str] = {
    "wifi": "Wi-Fi",
    "bt": "Bluetooth",
    "lte": "LTE",
    "nb": "Narrowband",
    "wb": "Wideband",
}
N_CLASSES = len(CLASS_KEYS)


def class_id(key: str) -> int:
    """Integer id (0..7) of a class key such as ``"wifi"``."""
    return CLASS_KEYS.index(key)
