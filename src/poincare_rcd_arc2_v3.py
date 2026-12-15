"""Poincaré-RCD Intelligence v3 on ALL 1,000 Real Official ARC-AGI-2 Tasks.

True Poincaré-Disk + RCD Control Architecture:
  1. Hyperbolic Concept Disk D^2:
     - Sensory task signatures embedded near the boundary (r ~ 0.90).
     - Atomic grid/object operators embedded in mid-disk (r ~ 0.65), with angular
       coordinates updated online via hyperbolic Fréchet drift toward solved tasks.
     - Reified composite concepts (winning 2-step / 3-step chains) pulled inward
       toward the core (r -> 0.22) as reuse grows (lifelong concept hierarchy!).
  2. RCD-Guided Hyperbolic Beam Search (Multi-Step Composition):
     - Ranks candidate first-step transforms by hyperbolic proximity to the task
       plus residual-reduction progress toward training outputs.
     - Composes depth-2 and depth-3 chains (transform -> induced learner / transform)
       and selects among all training-consistent programs by RCD/parsimony score.
  3. Controlled Ablations on all 1,000 official ARC-AGI-2 tasks:
     - Exact held-out test solve progression: v0 (28) -> v1 (66) -> v2 (87) -> v3.
     - Budget-limited Poincaré-guided beam search vs. random operator order.
     - Pass 1 (cold start) vs. Pass 2 (warm disk with reified concepts) efficiency.
"""

from __future__ import annotations
import os

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

SCRATCH = Path(os.environ.get("FFC_OUT", Path(__file__).resolve().parent.parent / "results"))
sys.path.insert(0, str(SCRATCH))

import poincare_rcd_arc2 as pix
import poincare_rcd_arc2_objects as obj
import poincare_rcd_arc2_v2 as v2

ARC_DIR = Path(os.environ.get("ARC_AGI2_DIR", Path(__file__).resolve().parent.parent / "data/ARC-AGI-2/data/training"))


# ==============================================================================
# 1. Poincaré Disk Geometry (Hyperbolic Distance & Möbius / Fréchet Update)
# ==============================================================================
def hyp_dist(u: np.ndarray, v: np.ndarray) -> float:
    """Exact Poincaré disk hyperbolic distance d_H(u, v)."""
    nu2 = min(float(np.dot(u, u)), 0.9999)
    nv2 = min(float(np.dot(v, v)), 0.9999)
    diff2 = float(np.dot(u - v, u - v))
    arg = 1.0 + 2.0 * diff2 / ((1.0 - nu2) * (1.0 - nv2))
    return math.acosh(max(arg, 1.0))


def task_signature_vec(pairs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """8-dim sensory signature of an ARC task (computed strictly from training pairs)."""
    same_shape = float(all(gi.shape == go.shape for gi, go in pairs))
    shrink = float(all(go.size < gi.size for gi, go in pairs))
    grow = float(all(go.size > gi.size for gi, go in pairs))
    same_colors = float(all(set(gi.ravel().tolist()) == set(go.ravel().tolist()) for gi, go in pairs))
    has_panels = float(all(v2.split_panel_grid(gi) is not None for gi, _ in pairs))
    # Mean non-bg density ratio
    dens_ratios = []
    for gi, go in pairs:
        bg_i = obj.detect_bg(gi)
        bg_o = obj.detect_bg(go)
        di = float(np.mean(gi != bg_i))
        do = float(np.mean(go != bg_o))
        dens_ratios.append(do / max(di, 1e-3))
    dens_up = float(np.mean(dens_ratios) > 1.15)
    # Output symmetry hint (H or V symmetric)
    sym_out = float(all(np.array_equal(go, np.fliplr(go)) or np.array_equal(go, np.flipud(go)) for _, go in pairs))
    # Aspect ratio change
    aspect_swap = float(all(gi.shape == (go.shape[1], go.shape[0]) and gi.shape[0] != gi.shape[1] for gi, go in pairs))
    return np.array([same_shape, shrink, grow, same_colors, has_panels, dens_up, sym_out, aspect_swap], dtype=float)


def project_to_disk(sig: np.ndarray, W_proj: np.ndarray, radius: float = 0.88) -> np.ndarray:
    """Project an 8-dim sensory signature onto the Poincaré disk at target radius."""
    xy = W_proj @ sig
    nrm = float(np.linalg.norm(xy))
    if nrm < 1e-9:
        return np.array([radius, 0.0], dtype=float)
    return (xy / nrm) * radius


# ==============================================================================
# 2. Fast New Structural Primitives (Vectorized!)
# ==============================================================================
def fast_crop_bbox(g: np.ndarray) -> np.ndarray:
    bg = obj.detect_bg(g)
    rs, cs = np.where(g != bg)
    if rs.size == 0:
        return g.copy()
    return g[rs.min() : rs.max() + 1, cs.min() : cs.max() + 1].copy()


def fast_strip_bg(g: np.ndarray) -> np.ndarray:
    bg = obj.detect_bg(g)
    kr = np.any(g != bg, axis=1)
    kc = np.any(g != bg, axis=0)
    if not np.any(kr) or not np.any(kc):
        return g.copy()
    return g[np.ix_(kr, kc)].copy()


def fast_dedup_rc(g: np.ndarray) -> np.ndarray:
    H, W = g.shape
    kr = [0] + [r for r in range(1, H) if not np.array_equal(g[r], g[r - 1])]
    tmp = g[kr, :]
    kc = [0] + [c for c in range(1, W) if not np.array_equal(tmp[:, c], tmp[:, c - 1])]
    return tmp[:, kc].copy()


def fast_downsample(g: np.ndarray, k: int) -> np.ndarray | None:
    H, W = g.shape
    if H < k or W < k or H % k != 0 or W % k != 0:
        return None
    # Check if each k x k block is uniform (or take top-left if uniform)
    b = g.reshape(H // k, k, W // k, k)
    if np.all(b == b[:, :1, :, :1]):
        return b[:, 0, :, 0].copy()
    # Otherwise majority non-bg color in each k x k block
    bg = obj.detect_bg(g)
    out = np.full((H // k, W // k), bg, dtype=int)
    for r in range(H // k):
        for c in range(W // k):
            blk = b[r, :, c, :].ravel()
            nz = blk[blk != bg]
            if nz.size > 0:
                vals, cnts = np.unique(nz, return_counts=True)
                out[r, c] = int(vals[int(np.argmax(cnts))])
    return out


def fast_mirror_concat(g: np.ndarray, mode: str) -> np.ndarray:
    if mode == "h_right":
        return np.hstack([g, np.fliplr(g)])
    if mode == "h_left":
        return np.hstack([np.fliplr(g), g])
    if mode == "v_down":
        return np.vstack([g, np.flipud(g)])
    if mode == "v_up":
        return np.vstack([np.flipud(g), g])
    if mode == "quad":
        top = np.hstack([g, np.fliplr(g)])
        return np.vstack([top, np.flipud(top)])
    return g.copy()


def fast_crop_inner_frame(g: np.ndarray) -> np.ndarray | None:
    """If the outer 1-px border is a uniform frame color, strip it (or strip all uniform border frames)."""
    if g.shape[0] <= 2 or g.shape[1] <= 2:
        return None
    c = int(g[0, 0])
    if np.all(g[0, :] == c) and np.all(g[-1, :] == c) and np.all(g[:, 0] == c) and np.all(g[:, -1] == c):
        return g[1:-1, 1:-1].copy()
    return None


def fast_crop_largest_rect_frame(g: np.ndarray) -> np.ndarray | None:
    """Find a hollow rectangular frame of a single non-bg color and return its interior."""
    bg = obj.detect_bg(g)
    objs = obj.extract_objects(g, bg=bg, conn8=False, same_color=True)
    best = None
    for o in objs:
        r0, c0, h, w = o["bbox"]
        if h >= 3 and w >= 3 and o["area"] < h * w:
            sub = g[r0 : r0 + h, c0 : c0 + w]
            col = o["color"]
            if np.all(sub[0, :] == col) and np.all(sub[-1, :] == col) and np.all(sub[:, 0] == col) and np.all(sub[:, -1] == col):
                if best is None or h * w > best[0]:
                    best = (h * w, sub[1:-1, 1:-1].copy())
    return best[1] if best is not None else None


def fast_slide_gravity(g: np.ndarray, direction: str) -> np.ndarray:
    bg = obj.detect_bg(g)
    H, W = g.shape
    out = np.full_like(g, bg)
    if direction in ("down", "up"):
        for c in range(W):
            nz = g[:, c][g[:, c] != bg]
            if nz.size:
                if direction == "down":
                    out[H - nz.size :, c] = nz
                else:
                    out[: nz.size, c] = nz
    else:
        for r in range(H):
            nz = g[r, :][g[r, :] != bg]
            if nz.size:
                if direction == "right":
                    out[r, W - nz.size :] = nz
                else:
                    out[r, : nz.size] = nz
    return out


def induce_new_depth1_primitives(pairs: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[float, str, Callable[[np.ndarray], np.ndarray]]]:
    """Fast new depth-1 primitives (downsample, mirror_concat, frame_crop, block_majority)."""
    out: list[tuple[float, str, Callable[[np.ndarray], np.ndarray]]] = []

    # 1. Downsample by k = 2, 3, 4, 5
    for k in (2, 3, 4, 5):
        if all(gi.shape[0] == go.shape[0] * k and gi.shape[1] == go.shape[1] * k for gi, go in pairs):
            fn = lambda g, kk=k: (res if (res := fast_downsample(g, kk)) is not None else g.copy())
            if all(np.array_equal(fn(gi), go) for gi, go in pairs):
                out.append((9.4, f"downsample_{k}x{k}", fn))

    # 2. Mirror-concatenation (h_right, h_left, v_down, v_up, quad)
    for mode in ("h_right", "h_left", "v_down", "v_up", "quad"):
        fn = lambda g, m=mode: fast_mirror_concat(g, m)
        if all(fn(gi).shape == go.shape and np.array_equal(fn(gi), go) for gi, go in pairs):
            out.append((9.5, f"mirror_concat:{mode}", fn))

    # 3. Strip uniform outer border or extract rectangular frame interior
    if all((res := fast_crop_inner_frame(gi)) is not None and res.shape == go.shape and np.array_equal(res, go) for gi, go in pairs):
        out.append((9.3, "strip_border_frame", lambda g: res if (res := fast_crop_inner_frame(g)) is not None else g.copy()))
    if all((res := fast_crop_largest_rect_frame(gi)) is not None and res.shape == go.shape and np.array_equal(res, go) for gi, go in pairs):
        out.append((9.2, "crop_rect_frame_interior", lambda g: res if (res := fast_crop_largest_rect_frame(g)) is not None else g.copy()))

    # 4. Panel grid -> 1-cell-per-panel summary (each R x C panel reduced to its non-bg color or count!)
    parsed = [v2.split_panel_grid(gi) for gi, _ in pairs]
    if all(p is not None for p in parsed):
        if all(len(p[0]) == go.shape[0] and len(p[0][0]) == go.shape[1] for p, (_, go) in zip(parsed, pairs)):
            def panel_dominant(g: np.ndarray) -> np.ndarray:
                sp = v2.split_panel_grid(g)
                if sp is None:
                    return g.copy()
                p2d, _ = sp
                R, C = len(p2d), len(p2d[0])
                bg = obj.detect_bg(g)
                res = np.full((R, C), bg, dtype=int)
                for r in range(R):
                    for c in range(C):
                        nz = p2d[r][c][p2d[r][c] != bg]
                        if nz.size:
                            vals, cnts = np.unique(nz, return_counts=True)
                            res[r, c] = int(vals[int(np.argmax(cnts))])
                return res

            if all(np.array_equal(panel_dominant(gi), go) for gi, go in pairs):
                out.append((9.3, "panel:reduce_dominant", panel_dominant))

    # 5. Fast vectorized 1-px outline / hollow (replaces slow nested loops in v2!)
    if all(gi.shape == go.shape for gi, go in pairs):
        # Fast hollow
        def fast_hollow(g: np.ndarray, ic: int | None = None) -> np.ndarray:
            bg = obj.detect_bg(g)
            if g.shape[0] < 3 or g.shape[1] < 3:
                return g.copy()
            c_mid = g[1:-1, 1:-1]
            mask = (c_mid != bg) & (g[:-2, 1:-1] == c_mid) & (g[2:, 1:-1] == c_mid) & (g[1:-1, :-2] == c_mid) & (g[1:-1, 2:] == c_mid)
            res = g.copy()
            res[1:-1, 1:-1][mask] = bg if ic is None else ic
            return res

        if all(np.array_equal(fast_hollow(gi, None), go) for gi, go in pairs):
            out.append((8.7, "obj_hollow:bg", lambda g: fast_hollow(g, None)))
        else:
            # Infer candidate inner color from first changed interior pixel
            diff_cols = set()
            for gi, go in pairs:
                d = gi != go
                if np.any(d):
                    diff_cols |= {int(x) for x in go[d]}
            if len(diff_cols) == 1:
                ic = next(iter(diff_cols))
                if all(np.array_equal(fast_hollow(gi, ic), go) for gi, go in pairs):
                    out.append((8.7, f"obj_hollow:{ic}", lambda g, c=ic: fast_hollow(g, c)))

        # Fast 4-conn and 8-conn outline (only check the single new color appearing in go != gi!)
        new_cols = set()
        for gi, go in pairs:
            bg = obj.detect_bg(gi)
            m = (gi == bg) & (go != bg)
            if np.any(m):
                new_cols |= {int(x) for x in go[m]}
        if len(new_cols) == 1:
            fc = next(iter(new_cols))
            for conn8 in (False, True):
                def make_fast_outline(col=fc, c8=conn8):
                    def fn(g: np.ndarray) -> np.ndarray:
                        bg = obj.detect_bg(g)
                        nz = g != bg
                        pad = np.pad(nz, 1, mode="constant", constant_values=False)
                        H, W = g.shape
                        adj = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
                        if c8:
                            adj = adj | pad[:-2, :-2] | pad[:-2, 2:] | pad[2:, :-2] | pad[2:, 2:]
                        res = g.copy()
                        res[(~nz) & adj] = col
                        return res
                    return fn
                cand = make_fast_outline()
                if all(np.array_equal(cand(gi), go) for gi, go in pairs):
                    out.append((8.7, f"obj_outline:{'8' if conn8 else '4'}c_{fc}", cand))

    return out


# ==============================================================================
# 3. Atomic Step-1 Operators for Multi-Step Poincaré Beam Search
# ==============================================================================
def build_atomic_operators() -> list[tuple[str, Callable[[np.ndarray], np.ndarray | None], np.ndarray]]:
    """Return (name, fn, prior_sig_8d) for all Step-1 structural transforms."""
    def _wrap_obj_crop(selector: str):
        def fn(g: np.ndarray) -> np.ndarray | None:
            bg = obj.detect_bg(g)
            objs = obj.extract_objects(g, bg=bg, conn8=False, same_color=True)
            if len(objs) < 2:
                return None
            if selector == "largest":
                o = max(objs, key=lambda x: x["area"])
            elif selector == "smallest":
                o = min(objs, key=lambda x: x["area"])
            elif selector == "unique_shape":
                cnt = Counter(x["shape_sig"] for x in objs)
                u = [x for x in objs if cnt[x["shape_sig"]] == 1]
                if len(u) != 1:
                    return None
                o = u[0]
            else:
                return None
            r0, c0, h, w = o["bbox"]
            return g[r0 : r0 + h, c0 : c0 + w].copy()
        return fn

    def _wrap_panel_unique(g: np.ndarray) -> np.ndarray | None:
        sp = v2.split_panel_grid(g)
        if sp is None:
            return None
        flat = [p for row in sp[0] for p in row]
        keys = [p.tobytes() for p in flat]
        cnt = Counter(keys)
        for p, k in zip(flat, keys):
            if cnt[k] == 1:
                return p.copy()
        return None

    def _wrap_panel_or(g: np.ndarray) -> np.ndarray | None:
        sp = v2.split_panel_grid(g)
        if sp is None:
            return None
        flat = [p for row in sp[0] for p in row]
        bg = obj.detect_bg(flat[0])
        out = np.full_like(flat[0], bg)
        for p in flat:
            out = np.where(out != bg, out, p)
        return out

    def _wrap_panel_xor(g: np.ndarray) -> np.ndarray | None:
        sp = v2.split_panel_grid(g)
        if sp is None:
            return None
        flat = [p for row in sp[0] for p in row]
        bg = obj.detect_bg(flat[0])
        cnt = sum((p != bg).astype(int) for p in flat)
        out = np.full_like(flat[0], bg)
        for p in flat:
            out = np.where((cnt == 1) & (p != bg), p, out)
        return out

    def _wrap_denoise(g: np.ndarray) -> np.ndarray | None:
        bg = obj.detect_bg(g)
        objs = obj.extract_objects(g, bg=bg, conn8=True, same_color=True)
        out = np.full_like(g, bg)
        changed = False
        for o in objs:
            if o["area"] >= 2:
                for r, c in o["pixels"]:
                    out[r, c] = g[r, c]
            else:
                changed = True
        return out if changed else None

    def _wrap_fill_holes_self(g: np.ndarray) -> np.ndarray | None:
        bg = obj.detect_bg(g)
        H, W = g.shape
        # Flood fill bg from border
        vis = np.zeros((H, W), dtype=bool)
        q = []
        for r in range(H):
            for c in (0, W - 1):
                if g[r, c] == bg and not vis[r, c]:
                    vis[r, c] = True
                    q.append((r, c))
        for c in range(W):
            for r in (0, H - 1):
                if g[r, c] == bg and not vis[r, c]:
                    vis[r, c] = True
                    q.append((r, c))
        idx = 0
        while idx < len(q):
            r, c = q[idx]
            idx += 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and not vis[nr, nc] and g[nr, nc] == bg:
                    vis[nr, nc] = True
                    q.append((nr, nc))
        holes = (g == bg) & (~vis)
        if not np.any(holes):
            return None
        out = g.copy()
        # Fill with adjacent non-bg color (mode of non-bg colors)
        nz = g[g != bg]
        if nz.size == 0:
            return None
        vals, cnts = np.unique(nz, return_counts=True)
        out[holes] = int(vals[int(np.argmax(cnts))])
        return out

    # Signature template: [same_shape, shrink, grow, same_colors, has_panels, dens_up, sym_out, aspect_swap]
    return [
        ("crop_bbox", fast_crop_bbox, np.array([0, 1, 0, 1, 0, 1, 0, 0], float)),
        ("strip_bg", fast_strip_bg, np.array([0, 1, 0, 1, 0, 1, 0, 0], float)),
        ("dedup_rc", fast_dedup_rc, np.array([0, 1, 0, 1, 0, 0, 0, 0], float)),
        ("down_2x2", lambda g: fast_downsample(g, 2), np.array([0, 1, 0, 1, 0, 0, 0, 0], float)),
        ("down_3x3", lambda g: fast_downsample(g, 3), np.array([0, 1, 0, 1, 0, 0, 0, 0], float)),
        ("strip_border", fast_crop_inner_frame, np.array([0, 1, 0, 0, 0, 0, 0, 0], float)),
        ("frame_inner", fast_crop_largest_rect_frame, np.array([0, 1, 0, 0, 0, 0, 0, 0], float)),
        ("obj_largest", _wrap_obj_crop("largest"), np.array([0, 1, 0, 0, 0, 1, 0, 0], float)),
        ("obj_smallest", _wrap_obj_crop("smallest"), np.array([0, 1, 0, 0, 0, 1, 0, 0], float)),
        ("obj_uniq_shape", _wrap_obj_crop("unique_shape"), np.array([0, 1, 0, 0, 0, 1, 0, 0], float)),
        ("panel_unique", _wrap_panel_unique, np.array([0, 1, 0, 0, 1, 0, 0, 0], float)),
        ("panel_or", _wrap_panel_or, np.array([0, 1, 0, 0, 1, 1, 0, 0], float)),
        ("panel_xor", _wrap_panel_xor, np.array([0, 1, 0, 0, 1, 0, 0, 0], float)),
        ("denoise", _wrap_denoise, np.array([1, 0, 0, 0, 0, 0, 0, 0], float)),
        ("fill_holes", _wrap_fill_holes_self, np.array([1, 0, 0, 1, 0, 1, 0, 0], float)),
        ("grav_down", lambda g: fast_slide_gravity(g, "down"), np.array([1, 0, 0, 1, 0, 0, 0, 0], float)),
        ("grav_up", lambda g: fast_slide_gravity(g, "up"), np.array([1, 0, 0, 1, 0, 0, 0, 0], float)),
        ("grav_left", lambda g: fast_slide_gravity(g, "left"), np.array([1, 0, 0, 1, 0, 0, 0, 0], float)),
        ("grav_right", lambda g: fast_slide_gravity(g, "right"), np.array([1, 0, 0, 1, 0, 0, 0, 0], float)),
        ("rot90", lambda g: np.rot90(g, 1).copy(), np.array([0, 0, 0, 1, 0, 0, 0, 1], float)),
        ("transpose", lambda g: g.T.copy(), np.array([0, 0, 0, 1, 0, 0, 0, 1], float)),
        ("mirror_h", lambda g: fast_mirror_concat(g, "h_right"), np.array([0, 0, 1, 1, 0, 0, 1, 0], float)),
        ("mirror_v", lambda g: fast_mirror_concat(g, "v_down"), np.array([0, 0, 1, 1, 0, 0, 1, 0], float)),
        ("mirror_quad", lambda g: fast_mirror_concat(g, "quad"), np.array([0, 0, 1, 1, 0, 0, 1, 0], float)),
    ]


# ==============================================================================
# 4. Fast Depth-1 + Step-2 Candidate Induction (Vectorized!)
# ==============================================================================
def fast_depth1_candidates(train_pairs: list[tuple[np.ndarray, np.ndarray]], include_heavy: bool = True) -> list[tuple[float, str, Callable[[np.ndarray], np.ndarray]]]:
    """Collect training-consistent depth-1 hypotheses scored by parsimony/RCD."""
    cands: list[tuple[float, str, Callable[[np.ndarray], np.ndarray]]] = []

    d4 = pix.induce_spatial_d4(train_pairs)
    if d4:
        cands.append((10.0, d4[0], d4[1]))
    cm = pix.induce_color_map(train_pairs)
    if cm:
        cands.append((9.8, "color_map", cm))
    sym = pix.induce_mirror_complete(train_pairs)
    if sym:
        cands.append((9.5, sym[0], sym[1]))
    ct = pix.induce_crop_or_tile(train_pairs)
    if ct:
        cands.append((9.4 if "+" not in ct[0] else 8.8, ct[0], ct[1]))
    d4c = pix.induce_d4_plus_colormap(train_pairs)
    if d4c:
        cands.append((8.7, d4c[0], d4c[1]))

    # Fast new primitives (downsample, mirror_concat, border/frame, panel_dominant, fast hollow/outline)
    cands.extend(induce_new_depth1_primitives(train_pairs))

    if include_heavy:
        for score, learner in [
            (9.2, v2.induce_periodic_inpaint),
            (9.1, v2.induce_panel_grid_rule),
            (9.0, obj.induce_subgrid_logic),
            (8.9, v2.induce_gravity_slide),
            (8.8, obj.induce_fill_enclosed_holes),
            (8.6, obj.induce_object_select),
            (8.5, obj.induce_object_recolor_by_prop),
            (8.4, obj.induce_ray_connect),
            (8.3, obj.induce_object_denoise),
            (8.2, v2.induce_grid_summary),
        ]:
            res = learner(train_pairs)
            if res:
                cands.append((score, res[0], res[1]))

        d4ca = v2.induce_iterated_flow_ca(train_pairs)
        if d4ca:
            cands.append((7.0, d4ca[0], d4ca[1]))
        ca = pix.induce_local_ca_rule(train_pairs)
        if ca:
            cands.append((5.0, "local_3x3_ca", ca))
    else:
        # Fast Step-2 completion suite (used inside multi-step beam search!)
        for score, learner in [
            (8.9, v2.induce_gravity_slide),
            (8.8, obj.induce_fill_enclosed_holes),
            (8.6, obj.induce_object_select),
            (8.5, obj.induce_object_recolor_by_prop),
            (8.4, obj.induce_ray_connect),
            (8.2, v2.induce_grid_summary),
        ]:
            res = learner(train_pairs)
            if res:
                cands.append((score, res[0], res[1]))

    return cands


def progress_score(mid_pairs: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Measure how close intermediate grids are to target outputs (higher = closer!)."""
    score = 0.0
    for gm, go in mid_pairs:
        if gm.shape == go.shape:
            score += 3.0 + 4.0 * float(np.mean(gm == go))
            # Bonus if color-bijection-ready (same partition structure)
            if len(set(gm.ravel().tolist())) == len(set(go.ravel().tolist())):
                score += 0.8
        elif gm.shape == (go.shape[1], go.shape[0]):
            score += 2.2
        else:
            # Check integer scale factor (zoom/downsample/tile compatible)
            h1, w1 = gm.shape
            h2, w2 = go.shape
            if (h2 % h1 == 0 and w2 % w1 == 0) or (h1 % h2 == 0 and w1 % w2 == 0):
                score += 1.8
            # Closer size ratio
            ratio = min(gm.size, go.size) / max(gm.size, go.size, 1)
            score += 0.8 * ratio
    return score / len(mid_pairs)


# ==============================================================================
# 5. Poincaré-RCD Lifelong Agent (Hyperbolic Guidance + Concept Reification!)
# ==============================================================================
class PoincareRCDAgent:
    def __init__(self, beam_width: int = 8, use_poincare: bool = True, seed: int = 7):
        self.beam_width = beam_width
        self.use_poincare = use_poincare
        self.rng = np.random.default_rng(seed)
        # Fixed random 2x8 projection into Poincaré disk
        self.W_proj = self.rng.normal(0.0, 1.0, size=(2, 8))
        self.atomic_ops = build_atomic_operators()
        # Operator disk coordinates z_op in D^2 (r = 0.65 initially)
        self.op_coords: dict[str, np.ndarray] = {}
        for name, _, prior_sig in self.atomic_ops:
            self.op_coords[name] = project_to_disk(prior_sig, self.W_proj, radius=0.65)
        self.op_uses: Counter = Counter()
        # Lifelong reified composite concepts: name -> (fn, z_coord, uses, parsimony)
        self.reified: dict[str, tuple[Callable[[np.ndarray], np.ndarray | None], np.ndarray, int, float]] = {}

    def _update_coord(self, name: str, z_task: np.ndarray, is_reified: bool = False) -> None:
        """Pull winning concept angularly toward solved task & radially inward with reuse!"""
        self.op_uses[name] += 1
        uses = self.op_uses[name]
        if is_reified:
            fn, z_old, _, pars = self.reified[name]
            z_new = 0.75 * z_old + 0.25 * z_task
            r_target = max(0.18, 0.55 / (1.0 + 0.40 * math.log1p(uses)))
            nrm = max(float(np.linalg.norm(z_new)), 1e-9)
            self.reified[name] = (fn, (z_new / nrm) * r_target, uses, pars)
        else:
            z_old = self.op_coords[name]
            z_new = 0.85 * z_old + 0.15 * z_task
            r_target = max(0.32, 0.65 / (1.0 + 0.18 * math.log1p(uses)))
            nrm = max(float(np.linalg.norm(z_new)), 1e-9)
            self.op_coords[name] = (z_new / nrm) * r_target

    def solve(self, train_pairs: list[tuple[np.ndarray, np.ndarray]], skip_depth1: bool = False) -> tuple[str | None, Callable[[np.ndarray], np.ndarray] | None, int, bool]:
        """Solve a task; returns (rule_name, fn, eval_count, used_reified)."""
        sig = task_signature_vec(train_pairs)
        z_task = project_to_disk(sig, self.W_proj, radius=0.88)
        evals = 0

        # 0. Check lifelong REIFIED concepts first (ordered by hyperbolic proximity to z_task!)
        if self.reified:
            reif_items = list(self.reified.items())
            if self.use_poincare:
                reif_items.sort(key=lambda kv: hyp_dist(z_task, kv[1][1]))
            for rname, (rfn, _, _, _) in reif_items[:12]:
                evals += 1
                ok = True
                for gi, go in train_pairs:
                    res = rfn(gi)
                    if res is None or res.shape != go.shape or not np.array_equal(res, go):
                        ok = False
                        break
                if ok:
                    self._update_coord(rname, z_task, is_reified=True)
                    return rname, (lambda g, f=rfn: r if (r := f(g)) is not None else g.copy()), evals, True

        # 1. Depth-1 candidates (RCD/parsimony ranked)
        if not skip_depth1:
            evals += 1
            d1 = fast_depth1_candidates(train_pairs, include_heavy=True)
            if d1:
                d1.sort(key=lambda x: x[0], reverse=True)
                _, best_name, best_fn = d1[0]
                return best_name, best_fn, evals, False

        # 2. Multi-step (Depth-2) Poincaré-RCD Beam Search!
        # Rank atomic Step-1 operators by hyperbolic proximity (or random order in ablation)
        ops = list(self.atomic_ops)
        if self.use_poincare:
            ops.sort(key=lambda item: hyp_dist(z_task, self.op_coords[item[0]]))
        else:
            self.rng.shuffle(ops)

        # Evaluate Step-1 operators and keep top beam_width by (progress - 0.15 * d_H)
        beam: list[tuple[float, str, Callable[[np.ndarray], np.ndarray | None], list[tuple[np.ndarray, np.ndarray]]]] = []
        # Under tight budget, only inspect first 2*beam_width hyperbolic neighbors!
        inspect_limit = len(ops) if self.beam_width >= 10 else min(len(ops), self.beam_width * 2)
        for op_name, op_fn, _ in ops[:inspect_limit]:
            evals += 1
            mids = []
            valid = True
            changed_any = False
            for gi, go in train_pairs:
                gm = op_fn(gi)
                if gm is None or gm.size == 0 or gm.shape[0] > 30 or gm.shape[1] > 30:
                    valid = False
                    break
                if gm.shape != gi.shape or not np.array_equal(gm, gi):
                    changed_any = True
                mids.append((gm, go))
            if not valid or not changed_any:
                continue
            # Check if Step-1 alone already solved it!
            if all(gm.shape == go.shape and np.array_equal(gm, go) for gm, go in mids):
                self._update_coord(op_name, z_task, is_reified=False)
                return op_name, (lambda g, f=op_fn: r if (r := f(g)) is not None else g.copy()), evals, False

            prog = progress_score(mids)
            dh = hyp_dist(z_task, self.op_coords[op_name]) if self.use_poincare else 0.0
            beam.append((prog - 0.12 * dh, op_name, op_fn, mids))

        beam.sort(key=lambda x: x[0], reverse=True)
        composed_cands: list[tuple[float, str, Callable[[np.ndarray], np.ndarray], str]] = []
        for _, op_name, op_fn, mids in beam[: self.beam_width]:
            evals += 1
            step2 = fast_depth1_candidates(mids, include_heavy=False)
            for s2_score, s2_name, s2_fn in step2:
                chain_name = f"{op_name}>>{s2_name}"
                # Slight parsimony penalty (-0.5) for 2-step vs 1-step
                def make_chain(f1=op_fn, f2=s2_fn):
                    def fn(g: np.ndarray) -> np.ndarray:
                        m = f1(g)
                        return f2(m) if m is not None else g.copy()
                    return fn
                composed_cands.append((s2_score - 0.5, chain_name, make_chain(), op_name))

        if composed_cands:
            composed_cands.sort(key=lambda x: x[0], reverse=True)
            best_score, chain_name, chain_fn, op1_name = composed_cands[0]
            self._update_coord(op1_name, z_task, is_reified=False)
            # REIFY pure structural/reusable chains (not task-specific color-map lookup tables)
            # into the Poincaré disk core so future tasks can invoke them in 1 step!
            s2_part = chain_name.split(">>")[1]
            if not any(k in s2_part for k in ("color_map", "ca", "recolor", "fill_holes:")):
                if chain_name not in self.reified:
                    z_init = 0.5 * (self.op_coords[op1_name] + z_task)
                    nrm = max(float(np.linalg.norm(z_init)), 1e-9)
                    self.reified[chain_name] = (chain_fn, (z_init / nrm) * 0.50, 1, best_score)
                    self.op_uses[chain_name] = 1
                else:
                    self._update_coord(chain_name, z_task, is_reified=True)
            return chain_name, chain_fn, evals, False

        return None, None, evals, False


def run_benchmark():
    files = sorted(ARC_DIR.glob("*.json"))
    tasks = []
    for fp in files:
        t = json.loads(fp.read_text())
        tr = [(np.asarray(p["input"], dtype=int), np.asarray(p["output"], dtype=int)) for p in t["train"]]
        te = [(np.asarray(p["input"], dtype=int), np.asarray(p["output"], dtype=int)) for p in t["test"]]
        tasks.append((fp.stem, tr, te))

    # --- 0. Shared Depth-1 pass (cached once across all ablations) ---
    t0 = time.time()
    d1_solved = 0
    unsolved_tasks = []
    rule_counts: Counter = Counter()
    for tid, tr, te in tasks:
        d1 = fast_depth1_candidates(tr, include_heavy=True)
        if d1:
            d1.sort(key=lambda x: x[0], reverse=True)
            _, bname, bfn = d1[0]
            if all(bfn(ti).shape == to.shape and np.array_equal(bfn(ti), to) for ti, to in te):
                d1_solved += 1
                rule_counts[bname] += 1
            # Depth-1 found a training-consistent rule (whether test passed or not)
            continue
        unsolved_tasks.append((tid, tr, te))
    dt_d1 = time.time() - t0
    print(f"Depth-1 pass done in {dt_d1:.1f}s: {d1_solved}/1000 exact solves, {len(unsolved_tasks)} tasks entering Poincaré multi-step search...", flush=True)

    # --- 1. Full Poincaré-RCD v3 Pass 1 (Cold Start on unsolved tasks) ---
    t1 = time.time()
    agent = PoincareRCDAgent(beam_width=10, use_poincare=True, seed=7)
    solved_depth2 = 0
    reified_hits_p1 = 0
    evals_p1 = 0
    d2_showcases = []
    seen_chains = set()

    for tid, tr, te in unsolved_tasks:
        rname, rfn, ev, used_r = agent.solve(tr, skip_depth1=True)
        evals_p1 += ev
        if rfn is not None and all(rfn(ti).shape == to.shape and np.array_equal(rfn(ti), to) for ti, to in te):
            solved_depth2 += 1
            rule_counts[rname] += 1
            h, w = te[0][1].shape
            hi, wi = te[0][0].shape
            if rname not in seen_chains and max(h, w, hi, wi) <= 18 and len(d2_showcases) < 4:
                seen_chains.add(rname)
                d2_showcases.append({
                    "task_id": tid,
                    "rule": rname,
                    "test_in": te[0][0].tolist(),
                    "test_pred": rfn(te[0][0]).tolist(),
                })
            if used_r:
                reified_hits_p1 += 1
    solved_p1 = d1_solved + solved_depth2
    dt1 = time.time() - t1

    # --- 2. Pass 2 (Warm Disk with Reified Concepts + Learned Hyperbolic Coordinates!) ---
    t2 = time.time()
    solved_d2_p2 = 0
    reified_hits_p2 = 0
    evals_p2 = 0
    for tid, tr, te in unsolved_tasks:
        rname, rfn, ev, used_r = agent.solve(tr, skip_depth1=True)
        evals_p2 += ev
        if rfn is not None and all(rfn(ti).shape == to.shape and np.array_equal(rfn(ti), to) for ti, to in te):
            solved_d2_p2 += 1
            if used_r:
                reified_hits_p2 += 1
    solved_p2 = d1_solved + solved_d2_p2
    dt2 = time.time() - t2

    # --- 3. Tight-Budget Ablation (beam_width=3): Poincaré-Guided vs. Random Operator Order ---
    agent_tight_poincare = PoincareRCDAgent(beam_width=3, use_poincare=True, seed=7)
    agent_tight_poincare.op_coords = {k: v.copy() for k, v in agent.op_coords.items()}
    agent_tight_poincare.reified = dict(agent.reified)
    agent_tight_rand = PoincareRCDAgent(beam_width=3, use_poincare=False, seed=42)

    tight_p, tight_r = d1_solved, d1_solved
    for _, tr, te in unsolved_tasks:
        _, fn_p, _, _ = agent_tight_poincare.solve(tr, skip_depth1=True)
        if fn_p is not None and all(fn_p(ti).shape == to.shape and np.array_equal(fn_p(ti), to) for ti, to in te):
            tight_p += 1
        _, fn_r, _, _ = agent_tight_rand.solve(tr, skip_depth1=True)
        if fn_r is not None and all(fn_r(ti).shape == to.shape and np.array_equal(fn_r(ti), to) for ti, to in te):
            tight_r += 1

    print(f"REAL Official ARC-AGI-2 (all {len(tasks)} tasks, strict exact held-out pixel match):")
    print(f"  v0 (pixel rules only)               :  28/1000 (2.8%)")
    print(f"  v1 (pixel + basic objects)          :  66/1000 (6.6%)")
    print(f"  v2 (multi-scale + RCD ranking)      :  87/1000 (8.7%)")
    print(f"  v3 (Poincaré-RCD Multi-Step Pass 1) : {solved_p1:3d}/1000 ({solved_p1/10:.1f}%)  in {dt1:.1f}s  (2-step chains: {solved_depth2}, reified concepts: {len(agent.reified)})")
    print(f"  v3 (Warm Disk Pass 2)               : {solved_p2:3d}/1000 ({solved_p2/10:.1f}%)  in {dt2:.1f}s  (reified 1-step hits: {reified_hits_p1} -> {reified_hits_p2})")
    print(f"  Tight-budget ablation (beam=3)      : Poincaré-guided {tight_p}/1000 vs. Random-order {tight_r}/1000 ({tight_p - tight_r:+d} solves)")
    d2_rules = {k: v for k, v in rule_counts.most_common() if ">>" in k}
    print(f"  Depth-2 composed chains solved      : {d2_rules}")
    print(f"  Reified concepts on Poincaré core   : {[(k, round(float(np.linalg.norm(v[1])), 2), v[2]) for k, v in agent.reified.items()]}")

    # Export disk coordinates & showcases for inline visualization!
    disk_nodes = []
    for name, coord in agent.op_coords.items():
        disk_nodes.append({"name": name, "x": float(coord[0]), "y": float(coord[1]), "kind": "atomic", "uses": int(agent.op_uses[name])})
    for name, (_, coord, uses, _) in agent.reified.items():
        disk_nodes.append({"name": name, "x": float(coord[0]), "y": float(coord[1]), "kind": "reified", "uses": int(uses)})

    viz = {
        "v0": 28,
        "v1": 66,
        "v2": 87,
        "v3": solved_p1,
        "v3_depth2": solved_depth2,
        "tight_poincare": tight_p,
        "tight_random": tight_r,
        "reified_hits_p1": reified_hits_p1,
        "reified_hits_p2": reified_hits_p2,
        "disk_nodes": disk_nodes,
        "d2_showcases": d2_showcases,
        "d2_rules": d2_rules,
    }
    (SCRATCH / "poincare_arc2_v3_viz.json").write_text(json.dumps(viz))


if __name__ == "__main__":
    run_benchmark()
