"""Server-side strategies: encrypted FedAvg (``BytesStrategy``) and plaintext FedAvg (``CustomFedAvg``)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import flwr as fl
import tenseal as ts
from flwr.common import EvaluateRes, FitRes, Scalar
from flwr.server.client_proxy import ClientProxy

from .common import save_results_as_pickle


def ndarrays_to_byteparam(ckks_vectors: List[ts.CKKSVector]) -> fl.common.Parameters:
    """Serialize a list of CKKS vectors into Flower Parameters."""
    return fl.common.ndarrays_to_parameters([vec.serialize() for vec in ckks_vectors])


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


class _HistoryMixin:
    """Run folder + config.json + round history shared by both strategies."""

    def _init_run(self, run_folder: Path, run_config: Optional[Dict]):
        self.all_history = []
        self.run_folder = run_folder
        self.run_folder.mkdir(parents=True, exist_ok=True)
        self.run_config = run_config or {}
        with open(self.run_folder / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.run_config, f, indent=2)

    def _save_history(self):
        save_results_as_pickle(history=self.all_history, file_path=self.run_folder / "all_rounds_history.json")

    def configure_fit(self, server_round, parameters, client_manager):
        instructions = super().configure_fit(server_round, parameters, client_manager)
        updated = []
        for client_proxy, fit_ins in instructions:
            fit_ins.config["server_round"] = server_round
            updated.append((client_proxy, fit_ins))
        return updated


class BytesStrategy(_HistoryMixin, fl.server.strategy.FedAvg):
    """FedAvg over CKKS ciphertexts: the server never sees plaintext weights."""

    def __init__(self, context, run_folder: Path, run_config: Dict = None,
                 reseed: Optional[Callable[[], None]] = None, **kwargs):
        # ``reseed`` reproduces scripts that reset the RNG when the strategy is built / aggregates.
        self._reseed = reseed or (lambda: None)
        self._reseed()
        super().__init__(**kwargs)
        self.context = context
        self._init_run(run_folder, run_config)

    def aggregate_fit(self, server_round, results, failures):
        self._reseed()
        print("Starting encrypted aggregation")
        if failures:
            print(f"⚠️  {len(failures)} client(s) failed.")
            for i, failure in enumerate(failures):
                print(f"  - Failure {i+1}: {repr(failure)}")

        all_encrypted = []
        for client, fit_res in results:
            chunks = [ts.ckks_vector_from(self.context, bytes(c))
                      for c in fl.common.parameters_to_ndarrays(fit_res.parameters)]
            all_encrypted.append(chunks)
        if not all_encrypted:
            print("❌ No valid client updates received. Skipping round.")
            return None, {}

        num_chunks = len(all_encrypted[0])
        num_examples_list = [fit_res.num_examples for _, fit_res in results]
        total_examples = sum(num_examples_list)
        aggregated_chunks = []
        for idx in range(num_chunks):
            weighted_sum = None
            for client_chunks, num_examples in zip(all_encrypted, num_examples_list):
                weighted_chunk = client_chunks[idx] * (num_examples / total_examples)
                weighted_sum = weighted_chunk if weighted_sum is None else weighted_sum + weighted_chunk
            aggregated_chunks.append(weighted_sum)

        m = lambda key: [fit_res.metrics.get(key, 0.0) for _, fit_res in results]
        losses = m("loss on local model")
        # NOTE: the original code guards several averages with ``if losses`` (same emptiness test).
        avg = lambda xs: sum(xs) / len(xs) if losses else 0.0
        avg_fit_time = _mean(m("fit_total_time"))
        avg_loss = _mean(losses)
        avg_accuracy = _mean(m("accuracy on personalized model"))

        print(f"⏱️ Round {server_round} average personalized loss: {avg_loss:.4f}")
        print(f"⏱️ Round {server_round} average personalized accuracy: {avg_accuracy:.4f}")
        print(f"⏱️ Round {server_round} average fit time: {avg_fit_time:.3f} s")

        new_params = ndarrays_to_byteparam(aggregated_chunks)
        round_metrics = {
            "round": server_round,
            "training time": avg(m("training time")),
            "fit_total_time": avg_fit_time,
            "loss value on personalized model": avg_loss,
            "encryption avg time": avg(m("encryption time")),
            "decryption avg time": avg(m("decryption time")),
            "aggregated_global_model_bytes": sum(len(param) for param in new_params.tensors),
            "avg_accuracy on personalized model": avg_accuracy,
            "avg_bandwidth from client": avg(m("sent_bytes")),
            "loss value before local training": avg(m("loss on global model before traning")),
            "accuracy on global model before training": avg(m("accuracy on global model")),
        }
        self.all_history.append(round_metrics)
        self._save_history()
        return new_params, round_metrics

    def configure_evaluate(self, server_round, parameters, client_manager):
        instructions = super().configure_evaluate(server_round, parameters, client_manager)
        updated = []
        for client, evaluate_ins in instructions:
            new_config = dict(evaluate_ins.config)
            new_config["server_round"] = server_round
            updated.append((client, fl.common.EvaluateIns(evaluate_ins.parameters, new_config)))
        return updated

    def aggregate_evaluate(self, server_round, results, failures):
        return _aggregate_evaluate(self, super(), server_round, results, failures)


class CustomFedAvg(_HistoryMixin, fl.server.strategy.FedAvg):
    """Plain FedAvg that also logs per-round metrics (the no-HE baseline)."""

    def __init__(self, run_folder: Path, run_config: Dict = None, **kwargs):
        super().__init__(**kwargs)
        self._init_run(run_folder, run_config)

    def aggregate_fit(self, server_round, results, failures):
        result = super().aggregate_fit(server_round, results, failures)
        aggregated_parameters = result[0]
        m = lambda key: [res.metrics.get(key, 0.0) for _, res in results]
        losses = m("loss on local model")
        round_metrics = {
            "round": server_round,
            "fit_total_time": _mean(m("fit_total_time")),
            "loss value on personalized model": _mean(losses),
            "avg_accuracy on personalized model": _mean(m("accuracy on personalized model")),
            "avg_bandwidth": (sum(m("sent_bytes")) / len(m("sent_bytes"))) if losses else 0.0,
            "global_model_bytes": sum(len(t) for t in aggregated_parameters.tensors),
        }
        self.all_history.append(round_metrics)
        self._save_history()
        return result

    def aggregate_evaluate(self, server_round, results, failures):
        result = super().aggregate_evaluate(server_round, results, failures)
        self.all_history.append({
            "round": server_round,
            "aggregated_loss": result[0],
            "aggregated_accuracy": result[1]["accuracy"],
            "avg_eval_time": _mean([r.metrics.get("eval_total_time", 0.0) for _, r in results]),
        })
        self._save_history()
        return result


def _aggregate_evaluate(self, parent, server_round, results, failures):
    """Evaluation aggregation used by the HE strategy (accuracy weighted by examples)."""
    if not results:
        return None, {}
    aggregated_loss, _ = parent.aggregate_evaluate(server_round, results, failures)
    total_examples = sum(r.num_examples for _, r in results)
    aggregated_accuracy = sum(r.metrics["accuracy"] * r.num_examples for _, r in results) / total_examples
    avg_eval_time = _mean([r.metrics.get("eval_total_time", 0.0) for _, r in results])
    self.all_history.append({
        "round": server_round,
        "aggregated_loss": float(aggregated_loss),
        "aggregated_accuracy": float(aggregated_accuracy),
        "avg_eval_time": avg_eval_time,
    })
    self._save_history()
    return float(aggregated_loss), {"accuracy": float(aggregated_accuracy), "eval_total_time": avg_eval_time}
