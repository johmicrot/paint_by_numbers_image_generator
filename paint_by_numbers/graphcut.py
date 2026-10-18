"""Graph-cut label assignment (Potts model solved by alpha-expansion).

Nearest-centre quantisation decides every pixel on colour alone, so inside
textured areas the label flips from pixel to pixel and the cleanup step then
has to glue blobs back together. Alpha-expansion on a Potts model instead
picks the labelling that minimises

    E(l) = sum_p |lab_p - c(l_p)|  +  lam * sum_{p~q} [l_p != l_q]

i.e. colour error (CIELAB Euclidean, roughly delta E) plus *lam* for every
pixel of boundary. *lam* therefore reads as "how many delta E of colour error
one pixel of boundary is worth": raising it dissolves speckle into its
surroundings and straightens wiggly edges, while boundaries where switching
would cost far more than lam stay exactly where the colours change.

Each expansion move only builds a graph over pixels that could possibly gain
from switching (unary increase below the summed incident edge weights), so
the per-label max-flow stays well below the full image size.
"""

import logging

import cv2
import maxflow
import numpy as np

from paint_by_numbers.color_reduction import rgb_to_lab_pixels

logger = logging.getLogger(__name__)


def _energy(idx, d_cur, lam) -> float:
    boundary = (idx[:, 1:] != idx[:, :-1]).sum() + (idx[1:] != idx[:-1]).sum()
    return float(d_cur.sum() + lam * boundary)


def _expand(alpha: int, lab, centers, idx, d_cur, lam: float, w_sum) -> int:
    """One alpha-expansion move. Updates *idx* and *d_cur* in place; returns pixels changed.

    Binary variable per candidate pixel: x=0 keep current label (source side),
    x=1 switch to alpha (sink side). Potts terms are encoded with the standard
    submodular reparametrisation; pixels that cannot gain are fixed and reach
    the graph only through their neighbours' unary terms.
    """
    d_a = np.linalg.norm(lab - centers[alpha], axis=2)
    cand = (idx != alpha) & (d_a - d_cur < w_sum)
    n = int(cand.sum())
    if n == 0:
        return 0
    nid = np.full(idx.shape, -1, dtype=np.int64)
    nid[cand] = np.arange(n)
    keep = d_cur[cand].astype(np.float64)
    switch = d_a[cand].astype(np.float64)

    ei, ej, cap, rcap = [], [], [], []
    for cp, cq, lp, lq, np_, nq in (
        (cand[:, :-1], cand[:, 1:], idx[:, :-1], idx[:, 1:], nid[:, :-1], nid[:, 1:]),
        (cand[:-1], cand[1:], idx[:-1], idx[1:], nid[:-1], nid[1:]),
    ):
        both = cp & cq
        same = both & (lp == lq)
        diff = both & (lp != lq)
        # Both candidates, same label: cost lam iff exactly one switches -> undirected link.
        ei.append(np_[same]); ej.append(nq[same])
        cap.append(np.full(int(same.sum()), lam)); rcap.append(np.full(int(same.sum()), lam))
        # Both candidates, different labels: E00=E01=E10=lam, E11=0
        #   -> directed link p->q of lam (cut when p keeps and q switches) and switch_q -= lam.
        ei.append(np_[diff]); ej.append(nq[diff])
        cap.append(np.full(int(diff.sum()), lam)); rcap.append(np.zeros(int(diff.sum())))
        switch[nq[diff]] -= lam
        # Candidate next to a fixed pixel: the fixed label is known, so the term is unary.
        m = cp & ~cq
        keep[np_[m]] += lam * (lp[m] != lq[m])
        switch[np_[m]] += lam * (lq[m] != alpha)
        m = ~cp & cq
        keep[nq[m]] += lam * (lp[m] != lq[m])
        switch[nq[m]] += lam * (lp[m] != alpha)

    ei = np.concatenate(ei).astype(np.int64)
    ej = np.concatenate(ej).astype(np.int64)
    g = maxflow.GraphFloat(n, len(ei))
    nodes = g.add_nodes(n)
    g.add_grid_tedges(nodes, switch, keep)  # source cap = cost of switching, sink cap = cost of keeping
    if len(ei):
        g.add_edges(ei, ej, np.concatenate(cap), np.concatenate(rcap))
    g.maxflow()
    sw = g.get_grid_segments(nodes)  # True = sink side = switch to alpha
    if not sw.any():
        return 0
    ys, xs = np.nonzero(cand)
    ys, xs = ys[sw], xs[sw]
    idx[ys, xs] = alpha
    d_cur[ys, xs] = d_a[ys, xs]
    return int(sw.sum())


def potts_labels(
    image: np.ndarray,
    centers_lab: np.ndarray,
    idx: np.ndarray,
    *,
    lam: float,
    max_cycles: int = 1,
    work_width: int = 0,
) -> np.ndarray:
    """Re-assign palette labels by minimising colour error plus *lam* per boundary pixel.

    Parameters
    ----------
    image       : (H, W, 3) uint8 RGB (the smoothed image the palette was fit on)
    centers_lab : (K, 3) palette in CIELAB
    idx         : (H, W) int initial labels (nearest-centre quantisation)
    lam         : boundary cost in delta E per pixel; 0 returns *idx* unchanged
    max_cycles  : passes over all labels; the first does nearly all the work
    work_width  : solve at this width when the image is wider, then upsample
                  the labels (nearest). Keeps the max-flows bounded on big photos.

    Returns
    -------
    (H, W) int32 label map
    """
    if lam <= 0:
        return idx
    full_h, full_w = idx.shape
    small = bool(work_width) and full_w > work_width
    if small:
        scale = work_width / full_w
        size = (work_width, max(1, int(round(full_h * scale))))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        idx = cv2.resize(idx.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    h, w = idx.shape

    lab = rgb_to_lab_pixels(image).reshape(h, w, 3)
    centers = centers_lab.astype(np.float32)
    idx = idx.astype(np.int32, copy=True)
    d_cur = np.linalg.norm(lab - centers[idx], axis=2)
    lam = float(lam)
    # Max possible pairwise saving per pixel = lam x number of neighbours.
    w_sum = np.full((h, w), 4.0 * lam, np.float32)
    w_sum[[0, -1], :] -= lam
    w_sum[:, [0, -1]] -= lam

    order = np.argsort(-np.bincount(idx.ravel(), minlength=len(centers)))  # largest labels first
    e0 = _energy(idx, d_cur, lam)
    for cycle in range(int(max_cycles)):
        changed = 0
        for alpha in order:
            changed += _expand(int(alpha), lab, centers, idx, d_cur, lam, w_sum)
        e1 = _energy(idx, d_cur, lam)
        logger.info("Graph cut cycle %d: %d px changed, energy %.4g -> %.4g", cycle + 1, changed, e0, e1)
        e0 = e1
        if changed == 0:
            break

    if small:
        idx = cv2.resize(idx.astype(np.uint8), (full_w, full_h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    return idx
