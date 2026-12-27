"""Paint mixing: how much of each tube of a paint set makes a given colour.

A paint set file (paint_sets/<id>.json) holds, for every tube, an absorption (K)
and a scattering (S) value in each of a few bands of the visible spectrum. A mix
is predicted with the Kubelka-Munk model of an opaque paint film: K and S add up
in proportion to the volumes of the tubes, and the reflectance of the film follows
from their ratio in each band. tools/fit_paint_set.py fits K and S to mixes whose
colour is known.

Colours are handled relative to the white and the black tube of the set: on the
sheet the white tube is white and the black tube is black, as in the painting.
"""

import json
import logging
import os
from functools import lru_cache
from itertools import combinations, product

import numpy as np
from scipy.optimize import least_squares
from skimage.color import deltaE_ciede2000, rgb2lab, xyz2lab
from skimage.color.colorconv import rgb_from_xyz, xyz_from_rgb

logger = logging.getLogger(__name__)

PAINT_SET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paint_sets")

_WHITE_XYZ = xyz_from_rgb.sum(axis=1)          # D65, the white of sRGB
# Amounts tried for every tube but the largest one (which is 100) when looking for a starting recipe
_GRID = (0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3, 6, 12, 25, 50, 100)
# A recipe is written with these numbers, times a power of ten
_NICE = np.array([1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10])
_SMALLEST_PART = 0.05                           # per 100 parts of the largest tube
_MEASURING_ERROR = 1.25                         # an amount is taken to be off by up to this factor
_COST_PER_TUBE = 0.5                            # delta E an extra tube in a recipe has to gain


def available_paint_sets():
    """Ids of the paint sets that ship with the program."""
    return sorted(f[:-5] for f in os.listdir(PAINT_SET_DIR) if f.endswith(".json"))


def _lobe(lam, mu, s_low, s_high):
    return np.exp(-0.5 * ((lam - mu) / np.where(lam < mu, s_low, s_high)) ** 2)


def _colour_matching(lam):
    """CIE 1931 colour matching functions, analytic fit of Wyman, Sloan and Shirley (2013)."""
    x = 1.056 * _lobe(lam, 599.8, 37.9, 31.0) + 0.362 * _lobe(lam, 442.0, 16.0, 26.7) \
        - 0.065 * _lobe(lam, 501.1, 20.4, 26.2)
    y = 0.821 * _lobe(lam, 568.8, 46.9, 40.5) + 0.286 * _lobe(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(lam, 437.0, 11.8, 36.0) + 0.681 * _lobe(lam, 459.0, 26.0, 13.8)
    return np.stack([x, y, z])


def band_matrix(count: int, from_nm: float, to_nm: float) -> np.ndarray:
    """(3, count) XYZ of a film that reflects everything in one band and nothing else.

    The bands split from_nm..to_nm evenly; the first and last also take the light
    outside that range. The light is daylight (a 6504 K black body), scaled so that
    a film reflecting everything is the white of sRGB.
    """
    lam = np.arange(380.0, 781.0, 1.0)
    metres = lam * 1e-9
    light = 1.0 / (metres ** 5 * (np.exp(1.4388e-2 / (metres * 6504.0)) - 1.0))
    weighted = _colour_matching(lam) * light
    edges = np.linspace(from_nm, to_nm, count + 1)
    band = np.clip(np.searchsorted(edges, lam, side="right") - 1, 0, count - 1)
    matrix = np.stack([np.bincount(band, weights=row, minlength=count) for row in weighted])
    return matrix * (_WHITE_XYZ / matrix.sum(axis=1))[:, None]


def film_reflectance(absorb: np.ndarray, scatter: np.ndarray) -> np.ndarray:
    """Kubelka-Munk reflectance of an opaque film from its absorption and scattering."""
    q = absorb / scatter
    return 1.0 / (1.0 + q + np.sqrt(q * q + 2.0 * q))


def _encode_srgb8(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.round(srgb * 255).astype(np.uint8)


def _nice_neighbours(value: float):
    """The two recipe numbers around *value* (the lower one is 0 below the smallest part)."""
    if value < _SMALLEST_PART:
        return 0.0, _SMALLEST_PART
    exponent = np.floor(np.log10(value))
    scale = 10.0 ** exponent
    i = int(np.searchsorted(_NICE, value / scale * (1 + 1e-9), side="right")) - 1
    return round(float(_NICE[i] * scale), 6), min(round(float(_NICE[min(i + 1, len(_NICE) - 1)] * scale), 6), 100.0)


def format_parts(parts: dict) -> str:
    """'W 100 + Y 6 + R 0.8': the tubes of a recipe, largest amount first."""
    return " + ".join(f"{code} {amount:g}" for code, amount in sorted(parts.items(), key=lambda kv: -kv[1]))


class PaintSet:
    """The tubes of one paint set and the colour of any mix of them."""

    def __init__(self, set_id: str):
        path = os.path.join(PAINT_SET_DIR, f"{set_id}.json")
        if not os.path.isfile(path):
            raise ValueError(f"unknown paint set '{set_id}'; available: {', '.join(available_paint_sets())}")
        with open(path) as f:
            data = json.load(f)
        self.id = set_id
        self.name = data["name"]
        self.codes = [t["code"] for t in data["tubes"]]
        self.names = [t["name"] for t in data["tubes"]]
        self.absorb = np.array([t["K"] for t in data["tubes"]], dtype=np.float64)
        self.scatter = np.array([t["S"] for t in data["tubes"]], dtype=np.float64)
        bands = data["bands"]
        self.bands_to_xyz = band_matrix(bands["count"], bands["from_nm"], bands["to_nm"])
        self._black = self.film_linear(self._one_tube(data["black"]))
        self._white = self.film_linear(self._one_tube(data["white"]))
        self._table = {}

    def _one_tube(self, code):
        parts = np.zeros(len(self.codes))
        parts[self.codes.index(code)] = 1.0
        return parts

    # ---- colour of a mix ------------------------------------------------------
    def film_xyz(self, parts: np.ndarray) -> np.ndarray:
        """(..., tubes) volumes -> (..., 3) XYZ of the dry film."""
        parts = np.asarray(parts, dtype=np.float64)
        reflectance = film_reflectance(parts @ self.absorb, parts @ self.scatter)
        return reflectance @ self.bands_to_xyz.T

    def film_linear(self, parts: np.ndarray) -> np.ndarray:
        """(..., tubes) volumes -> (..., 3) linear sRGB of the dry film."""
        return self.film_xyz(parts) @ rgb_from_xyz.T

    def _shown_linear(self, parts):
        return (self.film_linear(parts) - self._black) / (self._white - self._black)

    def mix_lab(self, parts: np.ndarray) -> np.ndarray:
        """(..., tubes) volumes -> (..., 3) CIELAB as shown on the sheet (white tube = white)."""
        return xyz2lab(self._shown_linear(parts) @ xyz_from_rgb.T)

    def mix_rgb(self, parts: np.ndarray) -> np.ndarray:
        """(..., tubes) volumes -> (..., 3) uint8 sRGB as shown on the sheet."""
        return _encode_srgb8(self._shown_linear(parts))

    # ---- recipe for a colour --------------------------------------------------
    def _candidates(self, max_tubes: int):
        """Starting recipes on a coarse grid, grouped by the tubes they use."""
        if max_tubes not in self._table:
            n = len(self.codes)
            grid = np.array(_GRID)
            rows, groups = [], []
            for used in range(1, max_tubes + 1):
                for tubes in combinations(range(n), used):
                    chunk = []
                    for base in tubes:
                        others = [t for t in tubes if t != base]
                        amounts = np.array(list(product(grid, repeat=len(others))), dtype=np.float64).reshape(len(grid) ** len(others), len(others))
                        parts = np.zeros((len(amounts), n))
                        parts[:, base] = 100.0
                        parts[:, others] = amounts
                        chunk.append(parts)
                    start = sum(len(r) for r in rows)
                    rows.extend(chunk)
                    groups.append((used, start, sum(len(r) for r in rows)))
            parts = np.vstack(rows)
            self._table[max_tubes] = (parts, self.mix_lab(parts), groups)
        return self._table[max_tubes]

    def _refine(self, target_lab, start):
        """Adjust the smaller amounts of *start* until the mix is closest to the target."""
        used = np.flatnonzero(start)
        base = used[np.argmax(start[used])]
        free = [t for t in used if t != base]
        if not free:
            return start

        def parts_of(x):
            parts = np.zeros(len(start))
            parts[base] = 100.0
            parts[free] = np.exp(x)
            return parts

        low, high = np.log(_SMALLEST_PART / 5), np.log(1000.0)
        x0 = np.clip(np.log(start[free]), low + 1e-6, high - 1e-6)
        fit = least_squares(lambda x: self.mix_lab(parts_of(x)) - target_lab, x0, bounds=(low, high), max_nfev=80)
        parts = parts_of(fit.x)
        return parts * (100.0 / parts.max())

    def _rounded(self, target_lab, parts):
        """Write *parts* with recipe numbers; of the ways to round, keep the closest to the target."""
        used = np.flatnonzero(parts)
        base = used[np.argmax(parts[used])]
        free = [t for t in used if t != base]
        options = [np.where(np.arange(len(parts)) == base, 100.0, 0.0)]
        for t in free:
            wider = []
            for amount in set(_nice_neighbours(parts[t])):
                for option in options:
                    option = option.copy()
                    option[t] = amount
                    wider.append(option)
            options = wider
        options = np.array(options)
        delta_e = deltaE_ciede2000(np.broadcast_to(target_lab, (len(options), 3)), self.mix_lab(options))
        best = int(delta_e.argmin())
        return options[best], float(delta_e[best])

    def sensitivity(self, parts: np.ndarray) -> float:
        """How far (CIEDE2000, root mean square) the mix moves when one amount is off
        by the measuring error. Low for a forgiving recipe, high for a touchy one."""
        used = np.flatnonzero(parts)
        off = np.repeat(parts[None, :], 2 * len(used), axis=0)
        for i, t in enumerate(used):
            off[2 * i, t] *= _MEASURING_ERROR
            off[2 * i + 1, t] /= _MEASURING_ERROR
        moved = deltaE_ciede2000(np.broadcast_to(self.mix_lab(parts), (len(off), 3)), self.mix_lab(off))
        return float(np.sqrt(np.mean(moved ** 2)))

    def recipe(self, target_lab, max_tubes: int = 4, tolerance: float = 2.0) -> dict:
        """A recipe for *target_lab* with at most *max_tubes* tubes.

        Of the recipes whose mix is within *tolerance* (CIEDE2000) of the closest
        possible mix, the one that should land closest in practice is chosen: a
        small distance to the target, forgiving of measuring errors, and few tubes.

        Returns {"parts": {code: amount, ...}, "rgb": uint8 (3,), "delta_e": float,
        "sensitivity": float}. Amounts are volumes, with 100 for the tube there is
        most of.
        """
        target_lab = np.asarray(target_lab, dtype=np.float64)
        parts, lab, groups = self._candidates(max_tubes)
        dist = ((lab - target_lab) ** 2).sum(axis=1)
        starts = []
        for used, a, b in groups:
            i = a + int(dist[a:b].argmin())
            starts.append((dist[i], used, i))
        starts.sort()
        chosen = starts[:8]
        for used in range(1, max_tubes):               # always look at the best simple recipes too
            chosen += [s for s in starts[8:] if s[1] == used][:2]
        found = {}
        for _, _, i in chosen:
            rounded, delta_e = self._rounded(target_lab, self._refine(target_lab, parts[i]))
            found[tuple(rounded)] = delta_e
        limit = min(found.values()) + tolerance
        scored = []
        for rounded, delta_e in found.items():
            if delta_e <= limit:
                rounded = np.array(rounded)
                touchy = self.sensitivity(rounded)
                cost = np.hypot(delta_e, touchy) + _COST_PER_TUBE * np.count_nonzero(rounded)
                scored.append((cost, delta_e, touchy, tuple(rounded)))
        _, delta_e, touchy, best = min(scored)
        best = np.array(best)
        return {
            "parts": {self.codes[t]: float(best[t]) for t in np.flatnonzero(best)},
            "rgb": self.mix_rgb(best),
            "delta_e": delta_e,
            "sensitivity": round(touchy, 2),
        }


@lru_cache(maxsize=None)
def get_paint_set(set_id: str) -> PaintSet:
    """The paint set *set_id*, loaded once."""
    return PaintSet(set_id)


def mix_palette(paint_set: PaintSet, centers_lab: np.ndarray, min_delta_e: float):
    """Replace every palette colour by the closest colour the paint set can mix.

    Two paints that end up closer than *min_delta_e* (CIEDE2000) are merged into one
    recipe for the colour halfway between them, because a painter could not tell
    them apart.

    Returns
    -------
    centers_rgb : (K', 3) uint8, sorted from dark to light
    recipes     : list of K' dicts: parts, rgb, delta_e, wanted_lab
    merged      : number of paints lost to merging
    """
    def solve(lab):
        found = paint_set.recipe(lab)
        found["wanted_lab"] = [round(float(v), 2) for v in lab]
        return found

    recipes = [solve(lab) for lab in np.asarray(centers_lab, dtype=np.float64)]
    merged = 0
    while len(recipes) > 1:
        lab = _rgb8_to_lab(np.array([r["rgb"] for r in recipes]))
        k = len(lab)
        dist = deltaE_ciede2000(np.repeat(lab[:, None, :], k, axis=1), np.repeat(lab[None, :, :], k, axis=0))
        np.fill_diagonal(dist, np.inf)
        a, b = np.unravel_index(int(dist.argmin()), dist.shape)
        if dist[a, b] >= min_delta_e:
            break
        halfway = (np.array(recipes[a]["wanted_lab"]) + np.array(recipes[b]["wanted_lab"])) / 2.0
        recipes = [r for i, r in enumerate(recipes) if i not in (a, b)] + [solve(halfway)]
        merged += 1

    lab = _rgb8_to_lab(np.array([r["rgb"] for r in recipes]))
    order = np.argsort(lab[:, 0], kind="stable")
    recipes = [recipes[i] for i in order]
    for r, shown in zip(recipes, lab[order]):
        r["delta_e"] = round(float(deltaE_ciede2000(np.array(r["wanted_lab"]), shown)), 2)
    return np.array([r["rgb"] for r in recipes], dtype=np.uint8), recipes, merged


def _rgb8_to_lab(rgb: np.ndarray) -> np.ndarray:
    return rgb2lab(rgb.reshape(1, -1, 3) / 255.0).reshape(-1, 3)


def save_recipes(path: str, paint_set: PaintSet, recipes: list, merged: int) -> None:
    with open(path, "w") as f:
        json.dump({
            "paint_set": paint_set.id,
            "merged": int(merged),
            "tubes": dict(zip(paint_set.codes, paint_set.names)),
            "paints": [{"number": i + 1, "parts": r["parts"], "rgb": [int(c) for c in r["rgb"]],
                        "wanted_lab": r["wanted_lab"], "delta_e": r["delta_e"],
                        "sensitivity": r["sensitivity"]} for i, r in enumerate(recipes)],
        }, f, indent=2)


def load_recipes(path: str):
    """Returns the recipes (one dict per paint) and the number of paints lost to merging."""
    with open(path) as f:
        data = json.load(f)
    return data["paints"], data["merged"]
