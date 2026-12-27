"""Fit the absorption and scattering of every tube of a paint set to mixes of known colour.

    python tools/fit_paint_set.py tools/paint_data/golden_intro_6_mixes.json golden-intro-6

Reads the colours of the tubes and of two-tube mixes at known volume ratios, fits
the Kubelka-Munk values used by paint_by_numbers/mixing.py and writes them to
paint_by_numbers/paint_sets/<id>.json. It also reports how well mixes left out of
the fit are predicted.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares
from skimage.color import deltaE_ciede2000, xyz2lab
from skimage.color.colorconv import rgb_from_xyz, xyz_from_rgb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paint_by_numbers.mixing import PAINT_SET_DIR, band_matrix, film_reflectance  # noqa: E402

BANDS, FROM_NM, TO_NM = 12, 400.0, 700.0
SMOOTH = 0.5          # how strongly neighbouring bands of one tube are kept alike

# Oklab <-> linear sRGB (Ottosson 2020)
_LMS_FROM_RGB = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                          [0.2119034982, 0.6806995451, 0.1073969566],
                          [0.0883024619, 0.2817188376, 0.6299787005]])
_OKLAB_FROM_LMS = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                            [1.9779984951, -2.4285922050, 0.4505937099],
                            [0.0259040371, 0.7827717662, -0.8086757660]])


def oklab_to_linear(oklab):
    return (np.linalg.inv(_LMS_FROM_RGB) @ ((np.linalg.inv(_OKLAB_FROM_LMS) @ np.asarray(oklab, float).T) ** 3)).T


def linear_to_oklab(linear):
    return (_OKLAB_FROM_LMS @ np.cbrt(_LMS_FROM_RGB @ np.asarray(linear, float).T)).T


def load_mixes(path):
    with open(path) as f:
        data = json.load(f)
    codes = list(data["tubes"])
    volumes, oklab, names = [], [], []
    for code in codes:
        v = np.zeros(len(codes))
        v[codes.index(code)] = 1
        volumes.append(v)
        oklab.append(data["tubes"][code]["oklab"])
        names.append(code)
    for pair, rows in data["pairs"].items():
        a, b = pair.split("/")
        for (parts_a, parts_b), colour in zip(data["ratios"], rows):
            v = np.zeros(len(codes))
            v[codes.index(a)], v[codes.index(b)] = parts_a, parts_b
            volumes.append(v / v.sum())
            oklab.append(colour)
            names.append(f"{pair} {parts_a}:{parts_b}")
    return data, codes, np.array(volumes), np.array(oklab), names


def fit(volumes, oklab, n_tubes, white, train=None):
    """Returns absorb (tubes, bands), scatter (tubes, bands), delta E of every mix."""
    to_xyz = band_matrix(BANDS, FROM_NM, TO_NM)
    centres = FROM_NM + (np.arange(BANDS) + 0.5) * (TO_NM - FROM_NM) / BANDS
    train = np.ones(len(volumes), bool) if train is None else train
    size = n_tubes * BANDS

    def unpack(p):
        log_s = p[:size].reshape(n_tubes, BANDS).copy()
        log_s[white] = 0.0                       # the white tube sets the scale
        return np.exp(p[size:].reshape(n_tubes, BANDS)), np.exp(log_s)

    def xyz(p, vol):
        absorb, scatter = unpack(p)
        return film_reflectance(vol @ absorb, vol @ scatter) @ to_xyz.T

    def residuals(p):
        error = (linear_to_oklab(xyz(p, volumes[train]) @ rgb_from_xyz.T) - oklab[train]) * 100
        error[:n_tubes] *= 3                     # the tubes themselves count three times
        log_s, log_k = p[:size].reshape(n_tubes, BANDS), p[size:].reshape(n_tubes, BANDS)
        bend = SMOOTH * np.concatenate([np.diff(log_s, 2, axis=1).ravel(), np.diff(log_k, 2, axis=1).ravel()])
        return np.concatenate([error.ravel(), bend, 0.02 * log_s.ravel()])

    # Start: every band takes the tube's red, green or blue reflectance.
    linear = np.clip(oklab_to_linear(oklab[:n_tubes]), 0.004, 0.97)
    start = np.where(centres[None, :] < 490, linear[:, 2:3], np.where(centres[None, :] < 585, linear[:, 1:2], linear[:, 0:1]))
    p0 = np.concatenate([np.zeros(size), np.log((1 - start) ** 2 / (2 * start)).ravel()])
    p = least_squares(residuals, p0, max_nfev=3000).x
    measured = xyz2lab(oklab_to_linear(oklab) @ xyz_from_rgb.T)
    absorb, scatter = unpack(p)
    return absorb, scatter, deltaE_ciede2000(measured, xyz2lab(xyz(p, volumes)))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    data, codes, volumes, oklab, names = load_mixes(sys.argv[1])
    white = codes.index("W")
    n = len(codes)

    held_out = []
    for ratio in data["ratios"]:
        left_out = np.array([name.endswith(f" {ratio[0]}:{ratio[1]}") for name in names])
        _, _, delta_e = fit(volumes, oklab, n, white, train=~left_out)
        held_out.append(delta_e[left_out])
        print(f"mixes {ratio[0]}:{ratio[1]} left out of the fit: delta E mean {delta_e[left_out].mean():.2f} "
              f"max {delta_e[left_out].max():.2f}")
    held_out = np.concatenate(held_out)

    absorb, scatter, delta_e = fit(volumes, oklab, n, white)
    worst = int(delta_e.argmax())
    print(f"all {len(names)} colours in the fit: delta E mean {delta_e.mean():.2f} max {delta_e.max():.2f} ({names[worst]})")

    out = {
        "name": data["name"],
        "source": data["source"] + " Fitted with tools/fit_paint_set.py.",
        "white": "W",
        "black": "K",
        "bands": {"count": BANDS, "from_nm": FROM_NM, "to_nm": TO_NM},
        "fit": {"colours": len(names), "delta_e_mean": round(float(delta_e.mean()), 2),
                "delta_e_max": round(float(delta_e.max()), 2),
                "left_out_delta_e_mean": round(float(held_out.mean()), 2),
                "left_out_delta_e_max": round(float(held_out.max()), 2)},
        "tubes": [{"code": c, "name": data["tubes"][c]["name"],
                   "K": [float(f"{v:.5g}") for v in absorb[i]], "S": [float(f"{v:.5g}") for v in scatter[i]]}
                  for i, c in enumerate(codes)],
    }
    path = os.path.join(PAINT_SET_DIR, f"{sys.argv[2]}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("written", path)


if __name__ == "__main__":
    main()
