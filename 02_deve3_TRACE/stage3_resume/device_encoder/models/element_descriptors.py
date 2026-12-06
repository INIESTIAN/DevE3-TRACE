from __future__ import annotations

import math

import torch

DESCRIPTOR_DIM = 18

_BLOCK_TO_ONE_HOT = {
    "s": (1.0, 0.0, 0.0, 0.0),
    "p": (0.0, 1.0, 0.0, 0.0),
    "d": (0.0, 0.0, 1.0, 0.0),
    "f": (0.0, 0.0, 0.0, 1.0),
}

# Pauling electronegativity, covalent radius (pm), vdW radius (pm),
# first ionization energy (eV), electron affinity (eV), atomic mass (u).
_KNOWN_PROPERTIES: dict[int, tuple[float, float, float, float, float, float]] = {
    1: (2.20, 31.0, 120.0, 13.598, 0.754, 1.008),
    5: (2.04, 85.0, 192.0, 8.298, 0.277, 10.81),
    6: (2.55, 76.0, 170.0, 11.260, 1.263, 12.011),
    7: (3.04, 71.0, 155.0, 14.534, -0.070, 14.007),
    8: (3.44, 66.0, 152.0, 13.618, 1.461, 15.999),
    9: (3.98, 57.0, 147.0, 17.423, 3.401, 18.998),
    14: (1.90, 111.0, 210.0, 8.152, 1.389, 28.085),
    15: (2.19, 107.0, 180.0, 10.487, 0.746, 30.974),
    16: (2.58, 105.0, 180.0, 10.360, 2.077, 32.06),
    17: (3.16, 102.0, 175.0, 12.968, 3.613, 35.45),
    32: (2.01, 122.0, 211.0, 7.900, 1.233, 72.630),
    33: (2.18, 119.0, 185.0, 9.815, 0.804, 74.922),
    34: (2.55, 120.0, 190.0, 9.752, 2.021, 78.971),
    35: (2.96, 120.0, 185.0, 11.814, 3.365, 79.904),
    42: (2.16, 154.0, 209.0, 7.092, 0.748, 95.95),
    50: (1.96, 139.0, 217.0, 7.344, 1.112, 118.710),
    51: (2.05, 139.0, 206.0, 8.641, 1.047, 121.760),
    52: (2.10, 138.0, 206.0, 9.010, 1.971, 127.60),
    53: (2.66, 139.0, 198.0, 10.451, 3.059, 126.904),
    74: (2.36, 162.0, 210.0, 7.864, 0.816, 183.84),
    82: (2.33, 146.0, 202.0, 7.417, 0.364, 207.2),
    83: (2.02, 148.0, 207.0, 7.286, 0.942, 208.980),
}


def build_element_descriptor_table() -> torch.Tensor:
    """Return normalized scalar descriptors indexed by atomic number 0..118."""

    rows = torch.zeros((119, DESCRIPTOR_DIM), dtype=torch.float32)
    for z in range(1, 119):
        period, group, block = _period_group_block(z)
        valence_s, valence_p, valence_d, valence_f = _valence_counts(group, block)
        known = 1.0 if z in _KNOWN_PROPERTIES else 0.0
        electronegativity, covalent_radius, vdw_radius, ionization, affinity, mass = _KNOWN_PROPERTIES.get(
            z, _fallback_properties(z, period, group)
        )
        rows[z] = torch.tensor(
            [
                z / 118.0,
                period / 7.0,
                group / 18.0,
                *_BLOCK_TO_ONE_HOT[block],
                valence_s / 2.0,
                valence_p / 6.0,
                valence_d / 10.0,
                valence_f / 14.0,
                electronegativity / 4.0,
                covalent_radius / 250.0,
                vdw_radius / 300.0,
                ionization / 25.0,
                max(affinity, 0.0) / 4.0,
                math.log(max(mass, 1.0)) / math.log(300.0),
                known,
            ],
            dtype=torch.float32,
        )
    return rows


def _period_group_block(z: int) -> tuple[int, int, str]:
    if z <= 2:
        return 1, 1 if z == 1 else 18, "s"
    if z <= 10:
        group = z - 2
        return 2, group if group <= 2 else group + 10, "s" if group <= 2 else "p"
    if z <= 18:
        group = z - 10
        return 3, group if group <= 2 else group + 10, "s" if group <= 2 else "p"
    if z <= 36:
        group = z - 18
        return 4, group, "s" if group <= 2 else "d" if group <= 12 else "p"
    if z <= 54:
        group = z - 36
        return 5, group, "s" if group <= 2 else "d" if group <= 12 else "p"
    if z <= 86:
        if 57 <= z <= 71:
            return 6, 3, "f"
        group = z - 54 if z <= 56 else z - 68
        return 6, group, "s" if group <= 2 else "d" if group <= 12 else "p"
    if 89 <= z <= 103:
        return 7, 3, "f"
    group = z - 86 if z <= 88 else z - 100
    return 7, min(max(group, 1), 18), "s" if group <= 2 else "d" if group <= 12 else "p"


def _valence_counts(group: int, block: str) -> tuple[float, float, float, float]:
    if block == "s":
        return float(min(group, 2)), 0.0, 0.0, 0.0
    if block == "p":
        return 2.0, float(max(group - 12, 0)), 0.0, 0.0
    if block == "d":
        return 2.0, 0.0, float(max(group - 2, 0)), 0.0
    return 2.0, 0.0, 1.0, 1.0


def _fallback_properties(z: int, period: int, group: int) -> tuple[float, float, float, float, float, float]:
    electronegativity = 1.2 + 1.8 * (group / 18.0)
    covalent_radius = max(55.0, 170.0 - 8.0 * group + 10.0 * period)
    vdw_radius = covalent_radius + 75.0
    ionization = 5.0 + 12.0 * (group / 18.0)
    affinity = 0.0
    mass = max(1.0, 2.1 * z)
    return electronegativity, covalent_radius, vdw_radius, ionization, affinity, mass
