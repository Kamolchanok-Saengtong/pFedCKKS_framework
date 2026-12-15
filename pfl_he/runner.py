"""Builds the Flower ClientApp/ServerApp for one (algorithm, dataset) pair and runs the simulation."""
from __future__ import annotations

import os
import sys
from functools import partial
from pathlib import Path
from typing import Optional

import flwr as fl
import tenseal as ts
from flwr.client import ClientApp
from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig

from .algorithms import CLIENTS
from .algorithms.fedper import get_backbone_params
from .common import get_params, save_model_as_json, set_seed, weighted_average
from .config import Config, parse_config
from .datasets import get_dataset
from .he import encrypt_params, make_context
from .registry import DEFAULTS, QUIRKS
from .strategies import BytesStrategy, CustomFedAvg


def make_client_fn(cfg: Config, spec, client_cls, quirks, fds, client_context: bytes):
    test_size = quirks.get("test_size", 0.2)

    def client_fn(context: Context) -> fl.client.Client:
        partition_id = int(context.node_config["partition-id"])
        partition = fds.load_partition(partition_id, "train")
        cid = os.getpid() if client_cls.split_model else None   # FedPer names head files by process id
        trainloader, testloader = spec.make_loaders(
            partition, cfg, test_size, reseed_global_rng=quirks.get("reseed_loader_rng", False))
        print(f"Client {partition_id}: {len(trainloader.dataset)} train / {len(testloader.dataset)} test examples")
        he_context = ts.context_from(client_context)
        save_model_as_json(
            file_path=cfg.run_folder / "client_sample" / f"client{partition_id}_samples.json",
            history={},
            client_id=partition_id,
            extra_results={"training examples": len(trainloader.dataset),
                           "validation examples": len(testloader.dataset)},
        )
        return client_cls(trainloader=trainloader, valloader=testloader, context=he_context,
                          partition_id=partition_id, cfg=cfg, spec=spec, quirks=quirks, cid=cid).to_client()

    return client_fn


def make_server_fn(cfg: Config, spec, client_cls, quirks, shared_context):
    cudnn = quirks.get("cudnn_deterministic", True)
    server_seed = quirks.get("server_seed", cfg.seed)
    reseed = partial(set_seed, cfg.seed, cudnn) if quirks.get("reseed_strategy") else None

    def server_fn(context: Context):
        set_seed(server_seed, cudnn)
        model = spec.make_model(cfg, split=client_cls.split_model)
        plain_params = get_backbone_params(model) if client_cls.backbone_only else get_params(model)

        if cfg.he:
            init = ndarrays_to_parameters(encrypt_params(plain_params, shared_context, cfg.poly))
            # NOTE (kept from the original scripts): the server is given the full context including the
            # secret key. Aggregation only needs the public parts (see ``server_context`` in ``main``).
            strategy = BytesStrategy(
                context=shared_context, run_folder=cfg.run_folder, reseed=reseed,
                fraction_fit=1, fraction_evaluate=1, initial_parameters=init,
                evaluate_metrics_aggregation_fn=weighted_average,
                run_config={"coeff_mod_bit_sizes": cfg.coeff_mod_bit_sizes, "global_scale": cfg.global_scale,
                            "poly_modulus_degree": cfg.poly, "use_he": cfg.he, "num_rounds": cfg.num_rounds,
                            "num_clients": cfg.num_clients, "float_16": cfg.float_16},
            )
        else:
            strategy = CustomFedAvg(
                run_folder=cfg.run_folder, fraction_fit=1, fraction_evaluate=1,
                initial_parameters=ndarrays_to_parameters(plain_params),
                evaluate_metrics_aggregation_fn=weighted_average,
                run_config={"use_he": cfg.he, "num_clients": cfg.num_clients,
                            "num_rounds": cfg.num_rounds, "float_16": cfg.float_16},
            )
        return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=cfg.num_rounds))

    return server_fn


def main(algo: str, dataset: str, argv: Optional[list] = None) -> None:
    # Ray workers must be able to ``import pfl_he``.
    repo_root = str(Path(__file__).resolve().parents[1])
    os.environ["PYTHONPATH"] = repo_root + os.pathsep + os.environ.get("PYTHONPATH", "")
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    quirks = QUIRKS.get((algo, dataset), {})
    cfg = parse_config(algo, dataset, DEFAULTS[(algo, dataset)], quirks, argv)
    spec = get_dataset(dataset)
    client_cls = CLIENTS[algo]

    cfg.run_folder.mkdir(parents=True, exist_ok=True)
    print(f"📁 Results will be saved to: {cfg.run_folder}")

    shared_context = make_context(cfg)
    server_context = shared_context.serialize(save_secret_key=False)  # noqa: F841 (see NOTE in server_fn)
    client_context = shared_context.serialize(save_secret_key=True)
    fds = spec.federated_dataset()

    set_seed(cfg.seed, quirks.get("cudnn_deterministic", True))
    client_app = ClientApp(client_fn=make_client_fn(cfg, spec, client_cls, quirks, fds, client_context))
    server_app = ServerApp(server_fn=make_server_fn(cfg, spec, client_cls, quirks, shared_context))

    import ray
    from flwr.simulation import run_simulation
    if cfg.device.lower() == "cpu":
        ray.init()
        backend_config = {"init_args": {}, "client_resources": {"num_cpus": 1, "num_gpus": 0}}
    else:
        ray.init(num_gpus=1)
        backend_config = {"init_args": {"num_gpus": 1}, "client_resources": {"num_cpus": 1, "num_gpus": 1}}
    run_simulation(server_app=server_app, client_app=client_app, num_supernodes=cfg.num_clients,
                   backend_name="ray", backend_config=backend_config, verbose_logging=True)
