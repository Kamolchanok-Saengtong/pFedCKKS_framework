# PFL-HE: Personalized Federated Learning with Homomorphic Encryption

Research code for evaluating personalized federated learning (PFL) algorithms when
model updates are protected with CKKS homomorphic encryption
([TenSEAL](https://github.com/OpenMined/TenSEAL)), built on [Flower](https://flower.ai/).

> TODO: add paper title, authors, venue/arXiv link and a BibTeX entry here.

## What's compared

| Algorithm | Folder | Notes |
|-----------|--------|-------|
| FedFinetune | `experiments/fine_tuning/` | |
| Ditto | `experiments/ditto/` | |
| FedPer | `experiments/fedper/` | shared backbone, local head |

Each algorithm has one script per dataset: `femnist.py` (FMNIST/FEMNIST), `celebA.py`, `sentiment.py` (Sentiment140).

HE settings are the CKKS coefficient-modulus bit sizes `[outer, inner, outer]` at a given
polynomial modulus degree (default 8192). The experiments sweep outer in {20,…,40} and inner in {18,…,38}
and compare against a no-HE baseline.

## Layout

```
pfl_he/        shared package (all the logic, written once)
  config.py      CLI + results-folder layout        registry.py   per-experiment defaults and quirks
  he.py          CKKS context, encrypt / decrypt    strategies.py encrypted + plain FedAvg servers
  datasets/      FEMNIST, CelebA, Sentiment140: partitioning, models, loaders
  algorithms/    FedFinetune, Ditto, FedPer clients     runner.py   builds and launches the simulation
experiments/   thin entry points, one per (algorithm, dataset): {fedper,ditto,fine_tuning}/{femnist,celebA,sentiment}.py
scripts/       shell runners (sweeps over seeds / primes, SLURM job, completeness checks)
analysis/      result parsing, error/accuracy/runtime tables, microbenchmarks, plots
notebooks/     original exploratory notebooks (the .py scripts were exported from these)
docs/figures/  figures used in the paper
legacy/        early prototypes kept for reference (not used by the current runs)
```

## Setup

```bash
python3.9 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Sentiment140 runs additionally need a precomputed embeddings file (`embs.json`, ~1 GB, not in the repo).
Put it in `data/embs.json` or set `EMBS_PATH`.

## Where results go

All outputs are written under one base directory, set with the `PFL_RESULTS_BASE`
environment variable (default `./results`). Each script also accepts `--results_base`.

```bash
export PFL_RESULTS_BASE=/path/to/big/disk
```

## Running

Single run (flags are shared across scripts):

```bash
cd experiments/ditto
python femnist.py --he true --poly 8192 --outer 40 --middle_prime 30 --seed 42 --num_rounds 20 --float_16 false
```

Sweeps: see `scripts/` (`run_experiment_<algo>.sh`, `run_celeba_seeds.sh`,
`run_ditto_sentiment_outer40.sh`, `slurm_fedper.sh` for the SLURM array job; edit the
`YOUR_PROJECT` path in it).

## Analysis

Scripts in `analysis/` read from `$PFL_RESULTS_BASE`:

- `parse_results.py`: aggregate runs into accuracy / bandwidth / runtime comparisons
- `full_result_test.py`: L1 error between HE and no-HE models
- `computation_time.py`, `microbenchmark.py`, `noise.py`: timing, per-prime microbenchmarks, CelebA noise analysis

## Notes

- Each entry point is ~10 lines and calls `pfl_he.runner.main(algo, dataset)`; the command line is unchanged
  (`--he --poly --outer --middle_prime --seed --float_16 --num_rounds --results_base --exp_name`, plus `--device cpu|gpu`).
- Defaults and small behavioural differences between the original scripts are kept on purpose and listed in
  `pfl_he/registry.py`; see `docs/REPRODUCIBILITY_NOTES.md` before comparing algorithms.
