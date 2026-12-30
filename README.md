# Geometric Cognition

A theory of cognition, and an AI that implements it.

Part of the [Dynamical Motif Systems Institute (DMSI)](https://dmsinstitute.org). New contributors: see [START_HERE.md](START_HERE.md).

**The theory** (`theory/`) treats cognition as geometry: problems, goals and concepts live in a
problem space with its own intrinsic metric, and thinking is flow through that space. The working
theory is in [`theory/theory.md`](theory/theory.md). The TAME formalization, with its intrinsic
problem-space metrics and preregistered tests, lives in [`tame-wm`](https://github.com/dms-institute/tame-wm).

**The AI** (`src/`) implements this theory. Given an input state `x`, inference propagates through a resolvent
**flow field**, roughly `K_res(z) = (I − αA(z))⁻¹ − I − αA(z)`, which composes multi-hop consequences.
Candidate operators and problem signatures are embedded on a Poincaré disk.
Hyperbolic proximity and RCD (parsimony) scoring decide which hypotheses and compositions to try first,
and winning compositions are reified as reusable concepts.

Theory and implementation are kept together on purpose. The experiments are tests of the theory,
so a change to a definition and the result it produces should land in the same commit.

## Status: research prototype

The test bed is ARC-AGI-2. These runs use no LLM and no pretraining, run on CPU,
and count only exact pixel matches on held-out test outputs. Numbers are on the
1,000-task **training** split, not the private evaluation set.

| Version | Script | Exact solves |
|---|---|---|
| v1: pixel rules and basic objects | `src/poincare_rcd_arc2.py` | 66 / 1000 |
| v2: multi-scale panels, D4 cellular automata, RCD/parsimony ranking | `src/poincare_rcd_arc2_v2.py` | 87 / 1000 |
| v2 ablation: picking the raw cellular-automaton memorizer first | (same) | 65 / 1000 |
| v3: Poincaré-guided 2–3 step composition and lifelong reification | `src/poincare_rcd_arc2_v3.py` | in progress |

The v2 ablation is the main result so far. When several rules fit every training pair,
ranking them by parsimony/RCD gives +22 exact solves over picking the memorizing rule.

## Running

```bash
git clone https://github.com/arcprize/ARC-AGI-2 data/ARC-AGI-2   # or set ARC_AGI2_DIR
pip install numpy
python src/poincare_rcd_arc2_v2.py
```

- `ARC_AGI2_DIR`: the folder of task JSON files (default `data/ARC-AGI-2/data/training`).
- `FFC_OUT`: where visualisation JSON is written (default `results/`).

Open the `results/*_visual.html` files in a browser to explore the Poincaré disk and solved tasks.

## Layout

```
src/       the AI: solvers and agents (poincare_rcd_*.py)
results/   visualisation data and HTML viewers from recorded runs
theory/    the theory (math)
```

## Related

- [`cffm`](https://github.com/dms-institute/cffm): Cognitive Flow Field Model — FEL-constrained spatiotemporal flow fields over the DMST world model.
- [`inference-engine`](https://github.com/dms-institute/inference-engine): fast runtime and kernels for this AI and for local LLMs.
- [`tame-wm`](https://github.com/dms-institute/tame-wm): the formal TAME world model and differential-geometric paper.
- [`dmst-wm`](https://github.com/dms-institute/dmst-wm): the DMST world model.

## License

Apache License 2.0. See [LICENSE](LICENSE).
