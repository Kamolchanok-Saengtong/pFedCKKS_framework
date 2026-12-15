"""Run configuration: CLI parsing and the results-folder layout.

One ``Config`` object replaces the module-level globals (``args``, ``use_he``,
``RUN_FOLDER``, ...) that every experiment script used to define on its own.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import List, Optional

ALGO_DIRS = {"fine_tuning": "fine_tuning", "ditto": "ditto", "fedper": "fedper"}


def _str2bool(x: str) -> bool:
    return x.lower() == "true"


@dataclass
class Config:
    algo: str
    dataset: str
    poly: int = 8192
    he: bool = True
    middle_prime: int = 40
    outer: int = 60
    seed: int = 42
    float_16: bool = False
    device: str = "gpu"
    results_base: str = "./results"
    exp_name: str = "round20_experiments"
    num_rounds: int = 60
    embs_path: str = "../embs.json"
    num_clients: int = 3
    # Some scripts wrote results outside <exp_name>/ (see registry.QUIRKS).
    exp_name_in_path: bool = True

    # ---- derived values -------------------------------------------------
    @property
    def coeff_mod_bit_sizes(self) -> List[int]:
        return [self.outer, self.middle_prime, self.outer]

    @property
    def global_scale(self) -> float:
        return 2 ** self.middle_prime

    @property
    def chunk_size(self) -> int:
        return self.poly // 2

    @property
    def base_results_path(self) -> Path:
        sub = f"{ALGO_DIRS[self.algo]}/results_{self.dataset}_full_experiment_{self.seed}"
        base = Path(self.results_base)
        if self.exp_name_in_path:
            base = base / self.exp_name
        return base / sub

    @property
    def run_folder(self) -> Path:
        base = self.base_results_path
        if self.he:
            suffix = f"run_{self.coeff_mod_bit_sizes}" + ("__float16" if self.float_16 else "")
            return base / suffix
        return base / ("NO_HE_MODE_FLOAT16" if self.float_16 else "NO_HE_MODE_NO_FLOAT16")


def build_parser(defaults: dict, with_embs: bool) -> argparse.ArgumentParser:
    """CLI shared by all experiments. ``defaults`` holds the per-script defaults."""
    p = argparse.ArgumentParser()
    p.add_argument("--poly", type=int, default=defaults["poly"],
                   help="Set the poly modulus degree (e.g., 8192, 16384)")
    p.add_argument("--he", type=_str2bool, default=defaults["he"],
                   help="Enable homomorphic encryption (True/False)")
    p.add_argument("--middle_prime", type=int, default=defaults["middle_prime"],
                   help="Set the middle prime bit size (e.g., 30, 32, 34...)")
    p.add_argument("--outer", type=int, default=defaults["outer"],
                   help="Bit size for outer prime (coeff_mod_bit_sizes[2])")
    p.add_argument("--seed", type=int, default=defaults["seed"], help="Random seed for reproducibility")
    p.add_argument("--float_16", type=_str2bool, default=defaults["float_16"], help="Enable half precision")
    p.add_argument("--device", type=str, default=defaults["device"], help="Device to use: 'cpu' or 'gpu'")
    p.add_argument("--results_base", type=str,
                   default=os.environ.get("PFL_RESULTS_BASE", "./results"),
                   help="Base path for storing results (default: $PFL_RESULTS_BASE or ./results)")
    p.add_argument("--exp_name", type=str, default=defaults["exp_name"],
                   help="Experiment folder name (e.g. round20_experiments, round5_test)")
    p.add_argument("--num_rounds", type=int, default=defaults["num_rounds"], help="Number of federated rounds")
    if with_embs:
        p.add_argument("--embs_path", type=str, default=defaults["embs_path"], help="Path to embs.json file")
    # Accepted for backwards compatibility with old runner scripts; they were never used.
    p.add_argument("--quick", type=_str2bool, default=False, help=argparse.SUPPRESS)
    p.add_argument("--partition", type=_str2bool, default=False, help=argparse.SUPPRESS)
    return p


def parse_config(algo: str, dataset: str, defaults: dict, quirks: dict, argv: Optional[list] = None) -> Config:
    ns = build_parser(defaults, with_embs=(dataset == "sentiment")).parse_args(argv)
    known = {f.name for f in fields(Config)}
    kwargs = {k: v for k, v in vars(ns).items() if k in known}
    return Config(algo=algo, dataset=dataset,
                  exp_name_in_path=quirks.get("exp_name_in_path", True), **kwargs)
