# Reproducibility notes

Found while merging the nine original experiment scripts into the shared `pfl_he` package.
Behaviour was preserved on purpose, so published numbers stay reproducible. Review these before
comparing algorithms in a paper.

## Differences between algorithms (kept as in the original scripts)
| Where | Difference |
|-------|-----------|
| Ditto x Sentiment | Client split is **90/10**; fine-tuning and FedPer use **80/20**. Results are written outside `<exp_name>/`. |
| FedPer x Sentiment | Server model seeded with a hard-coded `42` instead of `--seed`. |
| Sentiment (all) | Client split always uses `seed=42`, not `--seed`. |
| Fine-tuning x FEMNIST | Re-seeds in client and HE strategy; does not set the cudnn determinism flags. |
| Fine-tuning x Sentiment | Re-seeds when the HE strategy is built and on every aggregation. |
| Ditto/FedPer x CelebA | Re-seed numpy/random each time a client builds its loaders. |
| Defaults | `--float_16` and `--he` defaults differ per script (see `registry.py`); Ditto x CelebA defaults to `--he false`. |
| Fine-tuning | Falls back to the pre-training weights on NaN/Inf updates; Ditto and FedPer do not. |

## Things that look like bugs (kept; decide whether to fix)
- **FedPer evaluation head.** `fit` saves each client's head to `<run_folder>/client_states/`, but `evaluate`
  loads it from a *relative* `client_states/` folder, so evaluation uses a stale or freshly initialised head.
  Head files are also keyed by `os.getpid()`.
- **FedPer is not reproducible run to run**: heads are initialised in unseeded worker processes.
- **The server receives the full HE context including the secret key** (`shared_context`), although aggregation
  only needs the public part (`server_context` is computed but unused). This weakens the threat model.
- Runs are not bit-reproducible even for fine-tuning/Ditto: Ray returns client results in arrival order, which
  changes float summation order (relative differences around 1e-3 after two rounds).

## Bugs in the original scripts, fixed in the refactor
- `fedper/sentiment.py`: `args = parser.parse_args()` sat inside an `add_argument(` call (SyntaxError).
- `fedper/celebA.py`: `args.num_round` typo (AttributeError before any training).
- `ditto/sentiment.py`: `parse_args()` called before most flags were defined, so `--he/--poly/--seed/...`
  were rejected (argparse even abbreviates `--he` to `--help`, so the script printed its help text and exited 0), and
  output could not be redirected away from `/mnt/data-partition`.
- Several scripts called `load_dataset("flwrlabs/celeba")` at import time (unused; can trigger a full rebuild).
