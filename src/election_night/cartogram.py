"""Portugal drawn by votes: one square per parish, its area the votes cast there.

On a map drawn to scale the places that report first, small and spread out, cover the country, and
the cities that decide the night are specks. Here every parish is a square as large as its votes,
placed as close to where it is as the squares around it allow. The two archipelagos sit in the sea,
on the same scale of votes, their distances shortened.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

HEIGHT = 640.0  # the mainland, in drawing units
FILL = 0.24  # share of the mainland's frame that its squares would cover
GAP = 0.3  # between two squares
AZORES, MADEIRA = "40", "30"  # districts, as parishes.py names them
SHORTER = {AZORES: 0.17, MADEIRA: 0.5}  # distances inside each archipelago


def pushed_apart(home: np.ndarray, side: np.ndarray, steps: int = 1200) -> np.ndarray:
    """Moves overlapping squares away from each other, the larger one less, each leaning back home."""
    p = home.astype(float).copy()
    half = side / 2 + GAP / 2
    mass = side**2 + side.mean() ** 2 / 4
    reach = 2 * half.max()
    for step in range(steps):
        pull = 0.03 * max(0.0, 1 - 1.6 * step / steps) ** 2
        p += pull * (home - p)
        i, j = cKDTree(p).query_pairs(reach, p=np.inf, output_type="ndarray").T
        over = half[i, None] + half[j, None] - np.abs(p[j] - p[i])
        hit = (over > 1e-3).all(1)
        if not hit.any():
            if pull == 0:
                break
            continue
        i, j, over = i[hit], j[hit], over[hit]
        k = np.arange(len(i))
        axis = np.argmin(over, 1)
        way = np.where(p[j, axis] >= p[i, axis], 1.0, -1.0) * over[k, axis]
        lighter = mass[j] / (mass[i] + mass[j])
        shift, touching = np.zeros_like(p), np.zeros_like(p)
        np.add.at(shift, (i, axis), -way * lighter)
        np.add.at(shift, (j, axis), way * (1 - lighter))
        np.add.at(touching, (i, axis), 1)
        np.add.at(touching, (j, axis), 1)
        p += shift / np.sqrt(np.maximum(1, touching))
    return p


def layout(place: np.ndarray, votes: np.ndarray, district: np.ndarray) -> dict:
    """Centres and sides of the squares. `place` is north and east in km, as Transition.place."""
    east_south = np.c_[place[:, 1], -place[:, 0]]
    district = np.asarray(district).astype(str)
    mainland = (district != AZORES) & (district != MADEIRA)
    corner = east_south[mainland].min(0)
    scale = HEIGHT / (east_south[mainland].max(0) - corner)[1]
    width = (east_south[mainland].max(0) - corner)[0] * scale
    unit = np.sqrt(FILL * width * HEIGHT / votes[mainland].sum())
    side = unit * np.sqrt(votes)
    p = np.empty_like(east_south)
    p[mainland] = pushed_apart((east_south[mainland] - corner) * scale, side[mainland])
    left, top = (p[mainland] - side[mainland, None] / 2).min(0)
    bottom = (p[mainland] + side[mainland, None] / 2).max(0)[1]
    for name, shorter in SHORTER.items():
        here = district == name
        if not here.any():
            continue
        q = pushed_apart(east_south[here] * scale * shorter, side[here])
        q -= (q - side[here, None] / 2).min(0)
        size = (q + side[here, None] / 2).max(0)
        # the Azores off Coimbra, Madeira off the Alentejo coast: the sea the squares leave free
        at = (
            np.array([left, top + 0.42 * (bottom - top) - size[1] / 2])
            if name == AZORES
            else np.array([left, bottom - size[1]])
        )
        p[here] = q + at
    low = (p - side[:, None] / 2).min(0)
    p -= low
    frame = (p + side[:, None] / 2).max(0)
    return {"x": p[:, 0], "y": p[:, 1], "side": side, "unit": unit, "frame": frame}
