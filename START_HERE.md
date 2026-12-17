# Start here: Geometric Cognition

A theory of cognition, and an AI that implements it. The theory treats problems, goals and concepts as points in a problem space with its own metric, and thinking as flow through that space. The AI applies this to ARC-AGI-2 with no LLM and no pretraining, on CPU: a resolvent flow field plus Poincare-disk-guided search, ranked by RCD / parsimony.

## Setup

```bash
git clone https://github.com/arcprize/ARC-AGI-2 data/ARC-AGI-2   # or set ARC_AGI2_DIR
pip install -r requirements.txt
python src/poincare_rcd_arc2_v2.py
```

`FFC_OUT` sets where visualisation JSON goes (default `results/`). Open `results/*_visual.html` in a browser to explore solved tasks.

## Read in

1. [theory/theory.md](theory/theory.md): the working theory.
2. [README.md](README.md): status table (v1 66/1000, v2 87/1000 exact solves on the training split) and the parsimony ablation.
3. `src/`: solvers, in order `poincare_rcd_arc2.py`, `_v2.py`, `_v3.py`.

Settled: the v2 result and its ablation (parsimony ranking gives +22 solves over the memorizing rule). Open: v3 (multi-step composition and reification) is in progress, and the theory is a working paper. Theory and code change together: a change to a definition and the result it produces land in the same commit.

## Good first tasks

1. Reproduce the v2 number on your machine and report it.
2. Make v3's 2–3 step composition search faster with better pruning, without changing results.
3. Add a new primitive operator and report how many tasks it newly solves.
4. Write unit tests for the scoring and reification code.
5. Tighten a definition in `theory/theory.md` and show the experiment that tests it.

## How to contribute

1. Create a branch from `main` (for example `fix/short-description`).
2. Keep each change small and focused on one thing.
3. Run the checks listed above before you push.
4. Open a pull request against `main` on [DMSI Git](https://git.dmsinstitute.org/DMSI) and describe what changed and how you checked it.
5. Report exact solves on the 1,000-task training split with the command used. Do not tune on held-out test outputs.

## Who to ask

David (DMSI). Open an issue on DMSI Git for questions, or mention it in your pull request.
