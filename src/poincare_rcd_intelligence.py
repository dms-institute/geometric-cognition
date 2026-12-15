"""First Test of a Novel Intelligence: Poincaré Disk + Differentiable RCD Gradient Flow.

Compares three 40-parameter geometric world-model agents (5 seeds each) on a hidden
3-level hierarchical causal world (1 Root, 4 Latent Causes, 12 Primitives, 3 Noise Distractors):
  1. Poincare + RCD  (hyperbolic disk + Riemannian gradient of Task Loss - lambda * RCD)
  2. Poincare only   (Ablation A: lambda = 0, no RCD gradient)
  3. Euclidean + RCD (Ablation B: flat Euclidean distance, no hyperbolic disk)

Training sees ONLY 70% of pairwise causal transitions; testing evaluates ZERO-SHOT
generalization on the held-out 30% indirect multi-hop compositional transitions,
plus unsupervised hierarchy discovery (radial ordering r_root < r_latent < r_prim < r_noise).
"""

from __future__ import annotations
import os

import json
import math
from pathlib import Path

import numpy as np


# ==============================================================================
# 1. Hidden Hierarchical Causal World (20 nodes: 1 Root, 4 Latent, 12 Prim, 3 Noise)
# ==============================================================================
def build_hidden_world() -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Return (A_true, K_true_target, labels, roles).
    Roles: 0=Root (idx 0), 1=Latent (1..4), 2=Primitive (5..16), 3=Noise (17..19).
    """
    n = 20
    adj = np.zeros((n, n), dtype=float)

    # Root (0) <-> 4 Latent Causes (1..4)
    for c in range(1, 5):
        adj[0, c] = adj[c, 0] = 1.0

    # Latent causes also form a subtle semantic ring (1-2-3-4-1)
    for idx, c in enumerate(range(1, 5)):
        nxt = 1 + ((idx + 1) % 4)
        adj[c, nxt] = adj[nxt, c] = 0.5

    # Each Latent Cause c in 1..4 has 3 concrete Primitives
    for idx, c in enumerate(range(1, 5)):
        base = 5 + 3 * idx
        for p in range(base, base + 3):
            adj[c, p] = adj[p, c] = 1.0

    # Nodes 17, 18, 19 are pure disconnected noise distractors (0 true causal links)

    # Flux-conserving ground-truth causal propagator K_true = (I - alpha A_norm)^{-1} - I
    deg = adj.sum(axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
    A_norm = inv_sqrt[:, None] * adj * inv_sqrt[None, :]
    alpha = 0.72
    K_true = np.linalg.solve(np.eye(n) - alpha * A_norm, np.eye(n)) - np.eye(n)
    np.fill_diagonal(K_true, 0.0)

    labels = ["R0"] + [f"C{i}" for i in range(4)] + [f"P{i}" for i in range(12)] + [f"N{i}" for i in range(3)]
    roles = [0] + [1] * 4 + [2] * 12 + [3] * 3
    return adj, K_true, labels, roles


def make_train_test_masks(adj_true: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train mask: all direct links + 60% of indirect/non-link pairs.
    Test mask: HELD-OUT 40% of indirect multi-hop compositional pairs (never seen in training!).
    """
    n = adj_true.shape[0]
    rng = np.random.default_rng(seed + 1000)
    train_mask = np.zeros((n, n), dtype=bool)
    test_mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            is_direct = adj_true[i, j] > 0.0
            if is_direct:
                # Direct 1-step observations are in training
                train_mask[i, j] = train_mask[j, i] = True
            else:
                # Hold out 40% of indirect/distant pairs for zero-shot compositional generalization
                if rng.random() < 0.40:
                    test_mask[i, j] = test_mask[j, i] = True
                else:
                    train_mask[i, j] = train_mask[j, i] = True
    return train_mask, test_mask


# ==============================================================================
# 2. Geometric Causal Operator & Differentiable Resolvent RCD on Disk
# ==============================================================================
def pairwise_distances(Z: np.ndarray, geometry: str) -> np.ndarray:
    """Compute N x N pairwise distance matrix in Poincaré disk or flat Euclidean disk."""
    diff = Z[:, None, :] - Z[None, :, :]
    sq = np.sum(diff * diff, axis=-1)
    if geometry == "euclidean":
        return np.sqrt(sq + 1e-12)
    # Poincaré disk: d_H(u, v) = arccosh(1 + 2 ||u - v||^2 / ((1 - ||u||^2)(1 - ||v||^2)))
    r2 = np.sum(Z * Z, axis=-1)
    denom = np.maximum((1.0 - r2)[:, None] * (1.0 - r2)[None, :], 1e-6)
    arg = np.maximum(1.0 + 2.0 * sq / denom, 1.0 + 1e-12)
    D = np.arccosh(arg)
    np.fill_diagonal(D, 0.0)
    return D


def forward_model(
    Z: np.ndarray,
    geometry: str,
    kappa: float = 1.4,
    alpha: float = 0.72,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute geometric flux-conserving operator A(Z), total causal flow K_tot(Z), RC(Z), RCD(Z)."""
    n = Z.shape[0]
    D = pairwise_distances(Z, geometry)
    W = np.exp(-kappa * D)
    np.fill_diagonal(W, 0.0)

    # Local flux conservation (soft symmetric normalization with small floor eps so isolated noise nodes decay to 0!)
    deg = W.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(deg + 0.15)
    A = inv_sqrt[:, None] * W * inv_sqrt[None, :]

    I = np.eye(n)
    # Full resolvent flow (1-step + multi-hop indirect): used for world-model prediction
    R = np.linalg.solve(I - alpha * A, I)
    K_tot = R - I
    np.fill_diagonal(K_tot, 0.0)

    # Indirect resolvent (tau >= 2): used for RCD v0.1/v0.2!
    K_ind = R - I - alpha * A
    np.fill_diagonal(K_ind, 0.0)

    G = K_ind.T @ K_ind
    ev = np.maximum(np.linalg.eigvalsh(G), 0.0)
    rc = float(np.sum(np.log2(1.0 + ev)))
    denom = float(n) + float(np.sum(A * A))
    rcd = rc / denom
    return A, K_tot, rc, rcd


def loss_fn(
    Z: np.ndarray,
    K_true: np.ndarray,
    train_mask: np.ndarray,
    geometry: str,
    lam_rcd: float,
    kappa: float,
) -> tuple[float, float, float]:
    _, K_tot, _, rcd = forward_model(Z, geometry=geometry, kappa=kappa)
    err = K_tot[train_mask] - K_true[train_mask]
    mse = float(np.mean(err * err))
    # Tiny boundary barrier only to prevent numerical NaN at ||z|| -> 1
    r2 = np.sum(Z * Z, axis=-1)
    barrier = 1e-4 * float(np.sum(np.maximum(r2 - 0.90, 0.0) ** 2))
    total = mse - lam_rcd * rcd + barrier
    return total, mse, rcd


def train_agent(
    Z_init: np.ndarray,
    K_true: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    geometry: str,
    lam_rcd: float,
    kappa: float = 1.4,
    steps: int = 160,
    lr: float = 1.8,
) -> tuple[np.ndarray, dict[str, float]]:
    """Riemannian gradient flow on the Poincaré disk (or Euclidean gradient in flat space)."""
    Z = Z_init.copy()
    n = Z.shape[0]
    eps = 1e-4
    # Adam-style adaptive momentum on tangent space for smooth, fast convergence
    m_buf = np.zeros_like(Z)
    v_buf = np.zeros_like(Z)

    for step in range(1, steps + 1):
        base_loss, _, _ = loss_fn(Z, K_true, train_mask, geometry, lam_rcd, kappa)
        grad = np.zeros_like(Z)
        # Central-ish forward finite difference on 40 coordinates (fast: ~1.5ms/step)
        for i in range(n):
            for d in range(2):
                Z[i, d] += eps
                lp, _, _ = loss_fn(Z, K_true, train_mask, geometry, lam_rcd, kappa)
                Z[i, d] -= eps
                grad[i, d] = (lp - base_loss) / eps

        if geometry == "poincare":
            # Exact Poincaré Riemannian metric inverse: g^{-1}(z) = ((1 - ||z||^2)^2 / 4) I
            r2 = np.sum(Z * Z, axis=-1, keepdims=True)
            metric_inv = ((1.0 - r2) ** 2) / 4.0
            rgrad = metric_inv * grad
        else:
            rgrad = grad

        # Adam update
        b1, b2 = 0.85, 0.98
        m_buf = b1 * m_buf + (1.0 - b1) * rgrad
        v_buf = b2 * v_buf + (1.0 - b2) * (rgrad * rgrad)
        m_hat = m_buf / (1.0 - b1 ** step)
        v_hat = v_buf / (1.0 - b2 ** step)
        step_lr = lr * (0.04 if geometry == "poincare" else 0.025)
        Z = Z - step_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Project safely inside open disk ||z|| <= 0.95
        norms = np.linalg.norm(Z, axis=-1, keepdims=True)
        Z = np.where(norms > 0.95, Z * (0.95 / np.maximum(norms, 1e-9)), Z)

    # Final evaluation on held-out indirect multi-hop transitions!
    A_fin, K_tot, rc_fin, rcd_fin = forward_model(Z, geometry=geometry, kappa=kappa)
    train_mse = float(np.mean((K_tot[train_mask] - K_true[train_mask]) ** 2))
    test_mse = float(np.mean((K_tot[test_mask] - K_true[test_mask]) ** 2))
    test_r = float(np.corrcoef(K_tot[test_mask], K_true[test_mask])[0, 1])

    # Unsupervised hierarchy discovery: mean radius from centroid (or origin for Poincaré)
    if geometry == "poincare":
        radii = np.linalg.norm(Z, axis=-1)
    else:
        radii = np.linalg.norm(Z - Z.mean(axis=0, keepdims=True), axis=-1)

    r_root = float(radii[0])
    r_latent = float(np.mean(radii[1:5]))
    r_prim = float(np.mean(radii[5:17]))
    r_noise = float(np.mean(radii[17:20]))
    hier_gap = r_prim - r_latent
    noise_gap = r_noise - r_latent

    return Z, {
        "train_mse": train_mse,
        "test_mse": test_mse,
        "test_r": test_r,
        "rc": rc_fin,
        "rcd": rcd_fin,
        "r_root": r_root,
        "r_latent": r_latent,
        "r_prim": r_prim,
        "r_noise": r_noise,
        "hier_gap": hier_gap,
        "noise_gap": noise_gap,
    }


def main():
    adj_true, K_true, labels, roles = build_hidden_world()
    seeds = (1, 2, 3, 4, 5)
    configs = [
        ("Poincare + RCD", "poincare", 0.08, 1.35),
        ("Poincare only (lam=0)", "poincare", 0.00, 1.35),
        ("Euclidean + RCD", "euclidean", 0.08, 2.20),
    ]

    print("=== POINCARE DISK + RCD NOVEL INTELLIGENCE TEST (5 SEEDS, 20 CONCEPTS) ===")
    print(f"  {'Model':<22s} | {'Test r':>7s} | {'Test MSE':>8s} | {'RCD':>6s} | {'r_root':>6s} {'r_lat':>6s} {'r_prim':>6s} {'r_noise':>7s} | {'HierGap':>7s}")
    print("  " + "-" * 96)

    saved_viz = {}
    for name, geom, lam, kappa in configs:
        mets = []
        for s in seeds:
            rng = np.random.default_rng(s)
            # Identical scrambled initial positions inside disk r ~ U(0.1, 0.7)
            ang = rng.uniform(0, 2 * math.pi, size=20)
            rad = rng.uniform(0.15, 0.70, size=20)
            Z0 = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
            tr_m, te_m = make_train_test_masks(adj_true, seed=s)
            Z_fin, m = train_agent(Z0, K_true, tr_m, te_m, geometry=geom, lam_rcd=lam, kappa=kappa)
            mets.append(m)
            if s == 1 and name == "Poincare + RCD":
                A_fin, K_fin, _, _ = forward_model(Z_fin, geometry="poincare", kappa=kappa)
                saved_viz = {
                    "Z_init": Z0.tolist(),
                    "Z_fin": Z_fin.tolist(),
                    "A_fin": A_fin.tolist(),
                    "adj_true": adj_true.tolist(),
                    "labels": labels,
                    "roles": roles,
                    "metrics_seed1": m,
                }

        avg = {k: float(np.mean([x[k] for x in mets])) for k in mets[0]}
        std_r = float(np.std([x["test_r"] for x in mets]))
        print(
            f"  {name:<22s} | {avg['test_r']:>7.4f} | {avg['test_mse']:>8.5f} | {avg['rcd']:>6.3f} | "
            f"{avg['r_root']:>6.3f} {avg['r_latent']:>6.3f} {avg['r_prim']:>6.3f} {avg['r_noise']:>7.3f} | "
            f"{avg['hier_gap']:>+7.3f}"
        )
        saved_viz.setdefault("summary", {})[name] = avg

    out_path = (Path(os.environ.get("FFC_OUT", Path(__file__).resolve().parent.parent / "results")) / "poincare_rcd_viz.json")
    out_path.write_text(json.dumps(saved_viz))
    print(f"\nSaved visualization data to {out_path}")


if __name__ == "__main__":
    main()
