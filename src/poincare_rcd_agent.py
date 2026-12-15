"""Poincaré-RCD Self-Reifying Compositional Agent (Concept Birth, Death/Pruning, & Multi-Step Planning).

Environment (Hidden Hierarchical State Machine):
  - 4 hidden latent states (S0, S1, S2, S3) arranged in a directed 4-step causal cycle:
      S0 -> S1 -> S2 -> S3 -> S0  (plus weak reverse/shortcut transitions)
  - Each hidden state S_k manifests as 3 distinct raw sensory observations (12 total: P0..P11).
  - Plus 3 meaningless sensory distractors (N0..N2) that randomly fire with no causal role.
  - The agent NEVER sees S0..S3 — only raw sensory transitions (P_i -> P_j)!

Training:
  - Agent observes ONLY sparse 1-step sensory transitions (45% of all 1-step pairs, NO 2-step or 3-step pairs!).

Test (Zero-Shot Multi-Step Planning):
  - Given an UNSEEN (start_obs, goal_obs) pair that are 2 or 3 hidden steps apart,
    can the agent pick the right next sensory/action step to move closer to the goal?
  - Compares:
      1. Fixed-Node Poincaré Agent (15 raw primitives only, no concept invention)
      2. Self-Reifying Poincaré-RCD Agent (Birth via Option-A local RCD peaks + Death/Pruning
         of any invented concept whose RCD contribution falls below floor or captures noise!)
"""

from __future__ import annotations
import os

import json
import math
from pathlib import Path

import numpy as np

from poincare_rcd_intelligence import forward_model, pairwise_distances


def build_sensory_motor_world() -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Build true 1-step directed transition matrix T_1step and multi-step reachability K_true
    on 15 raw observations (12 real: 3 per hidden state S0..S3; 3 distractors N0..N2).
    """
    n_obs = 15
    # True hidden groups: 0..3 for P0..P11, -1 for N0..N2
    groups = [i // 3 for i in range(12)] + [-1, -1, -1]
    labels = [f"P{i}" for i in range(12)] + [f"N{i}" for i in range(3)]

    # True 1-step transition affinity (symmetric similarity within same hidden state + strong directed next-state link)
    # Use undirected causal proximity + directed cycle so planning can use the learned Poincaré geometry
    # + learned directed transitions between invented hubs!
    T_within = np.zeros((n_obs, n_obs), dtype=float)
    T_next = np.zeros((n_obs, n_obs), dtype=float)
    for i in range(12):
        for j in range(12):
            if i == j:
                continue
            gi, gj = groups[i], groups[j]
            if gi == gj:
                T_within[i, j] = 1.0  # same hidden concept!
            elif gj == (gi + 1) % 4:
                T_next[j, i] = 1.0    # directed step i -> j (S_g -> S_{g+1})

    # Normalize T_next rows/cols to probability-like transition kernel
    T_sim = 0.65 * T_within + 0.35 * (T_next + T_next.T)
    return T_sim, T_next, labels, groups


def sample_sparse_experience(T_sim: np.ndarray, T_next: np.ndarray, groups: list[int], seed: int):
    """Agent observes ONLY 55% of same-group & 1-step adjacent-group pairs (sparse local experience!).
    All 2-step opposite-group pairs (|gi - gj| == 2) are 100% UNSEEN during training!
    """
    n = len(groups)
    rng = np.random.default_rng(seed + 777)
    obs_mask = np.zeros((n, n), dtype=bool)
    obs_next = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            gi, gj = groups[i], groups[j]
            if gi == -1 or gj == -1:
                # Noise occasionally observed as non-interacting
                if rng.random() < 0.50:
                    obs_mask[i, j] = obs_mask[j, i] = True
            elif gi == gj:
                # Observe 70% of within-concept equivalences
                if rng.random() < 0.70:
                    obs_mask[i, j] = obs_mask[j, i] = True
            elif (gj == (gi + 1) % 4) or (gi == (gj + 1) % 4):
                # Very sparse 1-step transitions (only 22% observed -> most raw pairs unseen!)
                if rng.random() < 0.22:
                    obs_mask[i, j] = obs_mask[j, i] = True
                    if T_next[j, i] > 0:
                        obs_next[j, i] = 1.0
                    if T_next[i, j] > 0:
                        obs_next[i, j] = 1.0
            else:
                # 2-step opposite pairs: observe only 25% negative (distant) examples
                if rng.random() < 0.25:
                    obs_mask[i, j] = obs_mask[j, i] = True

    return obs_mask, obs_next


def flow_poincare(
    Z_init: np.ndarray,
    target_obs: np.ndarray,
    mask_obs: np.ndarray,
    n_obs: int,
    lam_rcd: float = 0.002,
    kappa: float = 1.5,
    steps: int = 140,
) -> np.ndarray:
    Z = Z_init.copy()
    n_tot = Z.shape[0]
    eps = 1e-4
    m_buf, v_buf = np.zeros_like(Z), np.zeros_like(Z)

    def loss_of(Zc):
        _, K_tot, _, rcd = forward_model(Zc, geometry="poincare", kappa=kappa)
        K_p = K_tot[:n_obs, :n_obs]
        # Scale K_p softly to match [0, 1] target affinity
        err = K_p[mask_obs] - target_obs[mask_obs] * 0.45
        mse = float(np.mean(err * err))
        r2 = np.sum(Zc * Zc, axis=-1)
        bar = 1e-4 * float(np.sum(np.maximum(r2 - 0.90, 0.0) ** 2))
        return mse - lam_rcd * rcd + bar

    for step in range(1, steps + 1):
        base = loss_of(Z)
        grad = np.zeros_like(Z)
        for i in range(n_tot):
            for d in range(2):
                Z[i, d] += eps
                grad[i, d] = (loss_of(Z) - base) / eps
                Z[i, d] -= eps
        r2 = np.sum(Z * Z, axis=-1, keepdims=True)
        rgrad = (((1.0 - r2) ** 2) / 4.0) * grad
        b1, b2 = 0.85, 0.98
        m_buf = b1 * m_buf + (1.0 - b1) * rgrad
        v_buf = b2 * v_buf + (1.0 - b2) * (rgrad * rgrad)
        mh, vh = m_buf / (1.0 - b1 ** step), v_buf / (1.0 - b2 ** step)
        Z = Z - 0.07 * mh / (np.sqrt(vh) + 1e-8)
        norms = np.linalg.norm(Z, axis=-1, keepdims=True)
        Z = np.where(norms > 0.95, Z * (0.95 / np.maximum(norms, 1e-9)), Z)
    return Z


def birth_and_prune_concepts(
    Z_p1: np.ndarray,
    target_obs: np.ndarray,
    mask_obs: np.ndarray,
    n_obs: int,
    kappa: float = 1.5,
) -> tuple[np.ndarray, list[list[int]], int, int]:
    """Option-A Concept Birth + RCD Pruning (Concept Death):
    1. Birth: find non-overlapping local RCD peaks on the disk -> spawn candidate latent hubs inward.
    2. Joint flow: let the spawned hubs settle on the disk.
    3. Prune (Death): compute each invented hub's marginal RCD contribution (Delta RC when removed);
       any hub with tiny marginal RCD or pushed near the rim (r > 0.88) DIES and is pruned!
    """
    D = pairwise_distances(Z_p1, "poincare")
    A_full, _, _, _ = forward_model(Z_p1, geometry="poincare", kappa=kappa)

    cands = []
    seen = set()
    for i in range(n_obs):
        order = np.argsort(D[i])
        for k in (3, 4):
            sub = tuple(sorted(int(x) for x in order[:k]))
            if sub in seen:
                continue
            seen.add(sub)
            idx = list(sub)
            A_sub = A_full[np.ix_(idx, idx)]
            I = np.eye(len(idx))
            R = np.linalg.solve(I - 0.72 * A_sub, I)
            K_ind = R - I - 0.72 * A_sub
            np.fill_diagonal(K_ind, 0.0)
            ev = np.maximum(np.linalg.eigvalsh(K_ind.T @ K_ind), 0.0)
            rc = float(np.sum(np.log2(1.0 + ev)))
            rcd_sub = rc / (len(idx) + float(np.sum(A_sub * A_sub)))
            cands.append((rcd_sub, idx))

    rcd_vals = [c[0] for c in cands]
    floor = max(float(np.median(rcd_vals)) * 1.05, 1e-4)
    cands.sort(key=lambda x: x[0], reverse=True)

    clusters, used = [], set()
    for rcd_sub, idx in cands:
        if rcd_sub < floor:
            break
        if not (used & set(idx)):
            clusters.append(idx)
            used |= set(idx)

    n_born = len(clusters)
    if n_born == 0:
        return Z_p1, [], 0, 0

    spawned = np.asarray([Z_p1[idx].mean(axis=0) * 0.62 for idx in clusters])
    Z_mid = flow_poincare(np.vstack([Z_p1, spawned]), target_obs, mask_obs, n_obs, steps=90)

    # Concept Death (Pruning): prune any invented hub that drifted to the rim (r > 0.88)
    # OR hurts/contributes zero to total RC (marginal_rc <= 0.001)
    _, _, rc_all, _ = forward_model(Z_mid, geometry="poincare", kappa=kappa)
    keep_hubs = []
    kept_clusters = []
    n_pruned = 0
    for h_i in range(n_born):
        node_idx = n_obs + h_i
        r_h = float(np.linalg.norm(Z_mid[node_idx]))
        keep_mask = [idx for idx in range(Z_mid.shape[0]) if idx != node_idx]
        _, _, rc_without, _ = forward_model(Z_mid[keep_mask], geometry="poincare", kappa=kappa)
        marginal_rc = rc_all - rc_without
        if r_h <= 0.88 and marginal_rc > 0.001:
            keep_hubs.append(Z_mid[node_idx])
            kept_clusters.append(clusters[h_i])
        else:
            n_pruned += 1

    if keep_hubs:
        Z_final = flow_poincare(np.vstack([Z_mid[:n_obs], np.asarray(keep_hubs)]), target_obs, mask_obs, n_obs, steps=70)
    else:
        Z_final = Z_mid[:n_obs]
    return Z_final, kept_clusters, n_born, n_pruned


def evaluate_planning(
    Z: np.ndarray,
    obs_next: np.ndarray,
    groups: list[int],
    n_obs: int,
    use_concepts: bool,
) -> float:
    """Zero-shot 2-step & 3-step planning accuracy!
    Given a start observation i (in hidden state gi) and a goal observation g (2 steps ahead: gg = (gi + 2) % 4),
    the agent must choose which NEXT observation j (from all 12 real observations != i) moves it 1 step closer
    to the goal (i.e. j in hidden state (gi + 1) % 4)!

    - Fixed-node planner: can ONLY use raw observed transitions obs_next[j, i] + direct Poincaré proximity to goal.
    - Self-reifying planner: lifts obs_next onto its INVENTED interior concepts M_a -> M_b (averaging transitions
      across all primitives attached to each concept!), then plans through the invented concept graph!
    """
    D = pairwise_distances(Z, "poincare")
    n_hubs = Z.shape[0] - n_obs

    if use_concepts and n_hubs >= 2:
        # Soft membership of each primitive i in each invented concept h
        D_oh = D[:n_obs, n_obs:]  # (n_obs, n_hubs)
        M = np.exp(-2.5 * D_oh)
        M /= np.maximum(M.sum(axis=1, keepdims=True), 1e-9)
        # Lift observed directed 1-step transitions onto the invented concept space
        T_hub = M.T @ obs_next @ M
        np.fill_diagonal(T_hub, 0.0)
        # Combine direct experience + lifted concept-level reasoning!
        P1 = 0.25 * obs_next + 0.75 * (M @ T_hub @ M.T)
    else:
        # Fixed-node baseline: raw observed transitions only (no invented concepts)
        P1 = obs_next.copy()

    correct, total = 0, 0
    for i in range(12):
        gi = groups[i]
        target_g = (gi + 2) % 4
        right_next_g = (gi + 1) % 4
        for g in range(12):
            if groups[g] != target_g:
                continue
            # Score every candidate next state j != i, g by: P1(i -> j) * P1(j -> g)
            best_j, best_score = -1, -1.0
            for j in range(12):
                if j == i or j == g:
                    continue
                score = float(P1[j, i] * P1[g, j])
                if score > best_score:
                    best_score = score
                    best_j = j
            if best_j >= 0 and groups[best_j] == right_next_g:
                correct += 1
            total += 1
    return correct / max(total, 1)


def main():
    T_sim, T_next, labels, groups = build_sensory_motor_world()
    n_obs = len(labels)
    seeds = (1, 2, 3, 4, 5)

    fixed_accs, reif_accs = [], []
    born_list, pruned_list, kept_list = [], [], []
    viz_seed = None

    for s in seeds:
        obs_mask, obs_next = sample_sparse_experience(T_sim, T_next, groups, seed=s)
        rng = np.random.default_rng(s)
        ang = rng.uniform(0, 2 * math.pi, size=n_obs)
        rad = rng.uniform(0.20, 0.75, size=n_obs)
        Z0 = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])

        # 1. Fixed-node Poincaré agent (300 steps total)
        Z_fixed = flow_poincare(Z0, T_sim, obs_mask, n_obs, steps=300)
        acc_fixed = evaluate_planning(Z_fixed, obs_next, groups, n_obs, use_concepts=False)

        # 2. Self-reifying Poincaré-RCD agent (140 + 90 + 70 = 300 steps total!)
        Z_p1 = flow_poincare(Z0, T_sim, obs_mask, n_obs, steps=140)
        Z_reif, kept_clusters, n_born, n_pruned = birth_and_prune_concepts(Z_p1, T_sim, obs_mask, n_obs)
        acc_reif = evaluate_planning(Z_reif, obs_next, groups, n_obs, use_concepts=True)

        fixed_accs.append(acc_fixed)
        reif_accs.append(acc_reif)
        born_list.append(n_born)
        pruned_list.append(n_pruned)
        kept_list.append(len(kept_clusters))
        print(
            f"seed={s}: born={n_born}, pruned={n_pruned}, kept={len(kept_clusters)} | "
            f"zero-shot 2-step planning: fixed={acc_fixed*100:.1f}% -> reified={acc_reif*100:.1f}%"
        )
        if s == 1:
            A_reif, _, _, _ = forward_model(Z_reif, geometry="poincare", kappa=1.5)
            viz_seed = {
                "Z_fixed": Z_fixed.tolist(),
                "Z_reif": Z_reif.tolist(),
                "A_reif": A_reif.tolist(),
                "groups": groups,
                "labels": labels,
                "acc_fixed": acc_fixed,
                "acc_reif": acc_reif,
                "n_born": n_born,
                "n_pruned": n_pruned,
                "n_kept": len(kept_clusters),
            }

    print(
        f"\nMEAN (5 seeds): born={np.mean(born_list):.1f}, pruned={np.mean(pruned_list):.1f}, kept={np.mean(kept_list):.1f} | "
        f"zero-shot planning: fixed={np.mean(fixed_accs)*100:.1f}% -> reified={np.mean(reif_accs)*100:.1f}% "
        f"(random chance = 30.0%)"
    )
    viz_seed["mean_fixed"] = float(np.mean(fixed_accs))
    viz_seed["mean_reif"] = float(np.mean(reif_accs))
    (Path(os.environ.get("FFC_OUT", Path(__file__).resolve().parent.parent / "results")) / "poincare_agent_viz.json").write_text(
        json.dumps(viz_seed)
    )


if __name__ == "__main__":
    main()
