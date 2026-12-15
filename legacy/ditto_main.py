# we naturally first need to import torch and torchvision
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor, Normalize, Compose
from datasets import load_dataset


def get_mnist_dataloaders(mnist_dataset, batch_size: int):
    pytorch_transforms = Compose([ToTensor(), Normalize((0.1307,), (0.3081,))])

    # Prepare transformation functions
    def apply_transforms(batch):
        batch["image"] = [pytorch_transforms(img) for img in batch["image"]]
        return batch

    mnist_train = mnist_dataset["train"].with_transform(apply_transforms)
    mnist_test = mnist_dataset["test"].with_transform(apply_transforms)

    # Construct PyTorch dataloaders
    trainloader = DataLoader(mnist_train, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(mnist_test, batch_size=batch_size)
    return trainloader, testloader


# Download dataset
mnist = load_dataset("ylecun/mnist")


import torch.nn as nn
import torch.nn.functional as F
class Net(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    

import time
import numpy as np
def train(net, trainloader, optimizer, device="cpu"):
    """Train the network on the training set."""
    criterion = torch.nn.CrossEntropyLoss()
    net.to(device)
    net.train()
    for batch in trainloader:
        images, labels = batch["image"].to(device), batch["label"].to(device)
        optimizer.zero_grad()
        loss = criterion(net(images), labels)
        loss.backward()
        optimizer.step()


def p_train(model_global, model_personal, trainloader, optimizer, mu, device="cpu"):
    """
    Train the personalized model using Ditto loss:
    Loss = CrossEntropy + (mu / 2) * ||theta_personal - theta_global||^2
    """
    criterion = torch.nn.CrossEntropyLoss()
    model_personal.to(device)
    model_global.to(device)

    model_personal.train()

    for batch in trainloader:
        images, labels = batch["image"].to(device), batch["label"].to(device)
        
        optimizer.zero_grad()

        # Standard prediction + loss
        outputs = model_personal(images)
        ce_loss = criterion(outputs, labels) # CrossEntropyLoss part

        # Compute L2 regularization term
        reg_loss = 0.0
        for p_per, p_glob in zip(model_personal.parameters(), model_global.parameters()):
            reg_loss += torch.norm(p_per - p_glob) ** 2. # ||theta_personal - theta_global||^2 term
        reg_loss = (mu / 2) * reg_loss # multiply by (mu / 2)

        # Combine
        total_loss = ce_loss + reg_loss # combine both terms
        total_loss.backward()
        optimizer.step()

def test(net, testloader, device):
    """Validate the network on the entire test set."""
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    net.to(device)
    net.eval()
    with torch.no_grad():
        for batch in testloader:
            images, labels = batch["image"].to(device), batch["label"].to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    return loss, accuracy

def run_centralised(
    trainloader, testloader, epochs: int, lr: float, momentum: float = 0.9
):
    """A minimal (but complete) training loop"""

    # instantiate the model
    model = Net(num_classes=10)

    # Discover device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # define optimiser with hyperparameters supplied
    optim = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    # train for the specified number of epochs
    for e in range(epochs):
        print(f"Training epoch {e} ...")
        train(model, trainloader, optim, device)

    # training is completed, then evaluate model on the test set
    loss, accuracy = test(model, testloader, device)
    print(f"{loss = }")
    print(f"{accuracy = }")



from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from flwr_datasets.partitioner import DirichletPartitioner
from flwr_datasets.partitioner import PathologicalPartitioner

NUM_PARTITIONS = 100

partitioner = IidPartitioner(num_partitions=NUM_PARTITIONS)
# Let's partition the "train" split of the MNIST dataset
# The MNIST dataset will be downloaded if it hasn't been already
fds = FederatedDataset(dataset="ylecun/mnist", partitioners={"train": partitioner})


# dirichlet_partitioner = DirichletPartitioner(
#     num_partitions=10, alpha=0.1, partition_by="label"
# )
# fds = FederatedDataset(dataset="ylecun/mnist", partitioners={"train":dirichlet_partitioner})


# pathological_partitioner = PathologicalPartitioner(
#     num_partitions=10, partition_by="label", num_classes_per_partition=2
# )
# fds = FederatedDataset(dataset="ylecun/mnist", partitioners={"train":pathological_partitioner})



import tenseal as ts
import flwr as fl
import random
import numpy as np
import argparse 

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--poly", type=int, default=8192, help="Set the poly modulus degree (e.g., 8192, 16384)")
parser.add_argument("--he", type=lambda x: x.lower() == "true", default=True, help="Enable homomorphic encryption (True/False)")
args = parser.parse_args()


poly_modulus_degree = args.poly
use_he = args.he
coeff_mod_bit_sizes=[60, 40, 60] 
global_scale = 2**coeff_mod_bit_sizes[1]



def get_context():
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_modulus_degree,
        coeff_mod_bit_sizes=coeff_mod_bit_sizes
    )
    context.generate_galois_keys()
    context.global_scale = global_scale
    return context

shared_context = get_context()
server_context = shared_context.serialize(save_secret_key=False)
client_context = shared_context.serialize(save_secret_key=True)

chunk_size = poly_modulus_degree//2
use_he = use_he



def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For cudnn backend — makes things deterministic 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def encrypt_params(params, context, poly_modulus_degree):
    """
    Encrypts model parameters using TenSEAL CKKS vectors.
    
    Args:
        params (List[np.ndarray]): List of model parameters (numpy arrays).
        context (ts.Context): TenSEAL context.
        poly_modulus_degree (int): Used to determine chunk size.

    Returns:
        List[List[ts.CKKSVector]]: Encrypted chunks for each parameter.
    """
    enc_params = []
    chunk_size = poly_modulus_degree // 2

    for p in params:
        flat = p.flatten()
        chunks = torch.split(torch.from_numpy(flat), chunk_size)

        encrypted_chunks = []
        for i, chunk in enumerate(chunks):
            # print(f"Chunk {i + 1}: length = {len(chunk)}")  # 👈 Add this line
            chunk_list = chunk.tolist()
            enc_vec = ts.ckks_vector(context, chunk_list)
            serialized_vec = enc_vec.serialize()
            encrypted_chunks.append(serialized_vec)

        enc_params.append(encrypted_chunks)

    return enc_params
import numpy as np
import tenseal as ts

def decrypt_params(flat_enc_list, context, model, chunk_size):
    decrypted_params = []
    state_dict_keys = list(model.state_dict().keys())
    
    idx = 0  # index in flat_enc_list
    
    for param_idx, key in enumerate(state_dict_keys):
        target_shape = model.state_dict()[key].shape
        param_size = np.prod(target_shape)  # total elements in this param
        
        # Calculate how many chunks this param should have based on chunk_size
        num_chunks = (param_size + chunk_size - 1) // chunk_size  # ceiling division
        
        enc_chunks = flat_enc_list[idx : idx + num_chunks]
        idx += num_chunks
        
        decrypted_chunks = []
        for serialized_vec in enc_chunks:
            ckks_vec = ts.ckks_vector_from(context, serialized_vec)  # Deserialize
            decrypted_chunks.extend(ckks_vec.decrypt())
        
        # Trim to the exact param size (in case last chunk was padded)
        decrypted_chunks = decrypted_chunks[:param_size]
        
        decrypted_array = np.array(decrypted_chunks, dtype=np.float32).reshape(target_shape)
        decrypted_params.append(decrypted_array)
    
    return decrypted_params


from collections import OrderedDict
from typing import Dict, Tuple

import torch 
from flwr.common import NDArrays, Scalar
from flwr.client import NumPyClient
import sys
import time
import os
import copy
class FlowerClient(fl.client.NumPyClient):
    set_seed(42)
    def __init__(self, trainloader, valloader,context) -> None:
        super().__init__()

        self.trainloader = trainloader
        self.valloader = valloader
        self.model = Net(num_classes=10)
        self.personal_model = copy.deepcopy(self.model)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.context = context
        self.last_fit_total_time = 0
        
    def fit(self, parameters, config):
        mu = config.get("mu", 1)  # value for personalized model
        print("==This is fit method==")
        start_total = time.time()
        server_round = config.get("server_round", -1)
        if use_he:
            # === HE mode ===
            start_decrypt = time.time()
            enc_param_list = [bytes(ndarray) for ndarray in parameters]
            chunked_enc_params = [enc_param_list]
            decrypted_params = decrypt_params(enc_param_list, self.context, self.model, chunk_size)
            end_decrypt = time.time()
            # print("== Decrypted parameter data types ==")
            # for i, param in enumerate(decrypted_params):
            #     print(f"Param {i}: type={type(param)}, dtype={param.dtype}, shape={param.shape}")
            
            for param_tensor, decrypted_np in zip(self.model.parameters(), decrypted_params):
                param_tensor.data = torch.from_numpy(decrypted_np).to(self.device)
        else:
            # === Plaintext mode ===
            set_params(self.model, parameters)
       
        
        start_train = time.time()
        # train for global model
        optim = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
        train(self.model, self.trainloader, optim, self.device)


        # train the personalized model
        optimizer_per = torch.optim.SGD(self.personal_model.parameters(), lr=0.01, momentum=0.9)
        p_train(self.model, self.personal_model, self.trainloader, optimizer_per, mu, self.device)
        loss_personalized, acc_personalized = test(self.personal_model, self.valloader, self.device)
        end_train = time.time()

        updated_params = [param_tensor.detach().cpu().numpy() for param_tensor in self.model.parameters()]

        if use_he:
            start_encrypt = time.time()
            encrypted_chunks = encrypt_params(updated_params, self.context, poly_modulus_degree)
            encrypted_bytes_list = [chunk for param in encrypted_chunks for chunk in param]
            end_encrypt = time.time()

            sent_bytes = sum(len(chunk) for chunk in encrypted_bytes_list)
            end_total = time.time()
            print("===Bandwidth usage===")
            print("Bandwidth with HE: ", sent_bytes)
            print("===Runtime performance===")
            print(f"⏱️ Decryption time: {end_decrypt - start_decrypt:.3f} s")
            print(f"⏱️ Training time: {end_train - start_train:.3f} s")
            print(f"⏱️ Encryption time: {end_encrypt - start_encrypt:.3f} s")
            print(f"⏱️ Total fit() time: {end_total - start_total:.3f} s")
            self.last_fit_total_time = end_total - start_total

            return encrypted_bytes_list, len(self.trainloader),{
                "fit_total_time": self.last_fit_total_time,
                "bandwidth": sent_bytes,
                "loss on local model": loss_personalized,
                "accuracy on personalized model": acc_personalized,
                "sent_bytes": sent_bytes
            }
        else:
            sent_bytes = sum(p.nbytes for p in updated_params)
            end_total = time.time()
            print("===Bandwidth usage===")
            print("Bandwidth without HE: ", sent_bytes)
            print("===Runtime performance===")
            print(f"⏱️ Training time: {end_train - start_train:.3f} s")
            print(f"⏱️ Total fit() time: {end_total - start_total:.3f} s")
            self.last_fit_total_time = end_total - start_total

            return get_params(self.model), len(self.trainloader),{
                "fit_total_time": self.last_fit_total_time,
                "bandwidth": sent_bytes,
            }

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]):
        print("==This is evaluate method==")
        server_round = config.get("server_round", -1) 
        print(f"== Evaluation at Round {server_round} ==")
        start_eval = time.time()
        if use_he:
            flat_enc_params = [bytes(ndarray) for ndarray in parameters]
            received_bytes = sum(len(chunk) for chunk in flat_enc_params)
            decrypted_params = decrypt_params(flat_enc_params, self.context, self.model,chunk_size=poly_modulus_degree // 2)
            for param_tensor, decrypted_np in zip(self.model.parameters(), decrypted_params):
                param_tensor.data = torch.from_numpy(decrypted_np).to(self.device)
        else:
            set_params(self.model, parameters)
            received_bytes = sum(p.nbytes for p in parameters)
            
        loss, accuracy = test(self.model, self.valloader, self.device)
        end_eval = time.time()
        print(f"⏱️ Total evaluate() time: {end_eval - start_eval:.3f} s")

        metrics = {
            "accuracy": float(accuracy),
            "eval_total_time": end_eval - start_eval,
            "fit_total_time": self.last_fit_total_time,
        }
        # if self.last_fit_total_time is not None:
        #     metrics["fit_total_time"] = self.last_fit_total_time
    
        return float(loss), len(self.valloader), metrics #{"accuracy": float(accuracy)}

# # Two auxhiliary functions to set and extract parameters of a model
def set_params(model, parameters):
    """Replace model parameters with those passed as `parameters`."""

    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.from_numpy(v) for k, v in params_dict})
    # now replace the parameters
    model.load_state_dict(state_dict, strict=True)

def get_params(model):
    """Extract model parameters as a list of NumPy arrays."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]



from flwr.common import Context
from flwr.client import ClientApp
   

def client_fn(context: Context) -> fl.client.Client:
    """Returns a FlowerClient containing its data partition."""

    partition_id = int(context.node_config["partition-id"])
    partition = fds.load_partition(partition_id, "train")
    # partition into train/validation
    partition_train_val = partition.train_test_split(test_size=0.1, seed=42)

    # Let's use the function defined earlier to construct the dataloaders
    # and apply the dataset transformations
    trainloader, testloader = get_mnist_dataloaders(partition_train_val, batch_size=32)
    context = ts.context_from(client_context)

    return FlowerClient(trainloader=trainloader, valloader=testloader,context=context).to_client()


# Concstruct the ClientApp passing the client generation function
client_app = ClientApp(client_fn=client_fn)

from typing import List
from flwr.common import Metrics


from typing import List
from flwr.common import Metrics

# Define metric aggregation function
def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    # Multiply accuracy of each client by number of examples used
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]

    # Aggregate and return custom metric (weighted average)
    return {"accuracy": sum(accuracies) / sum(examples)}

import json
import os
import pickle
from logging import INFO
from pathlib import Path
from typing import Dict, Optional, Union
from flwr.common import log
from flwr.server import Server
from flwr.server.history import History

PROJECT_DIR = Path.cwd()  # Current working directory

def save_results_as_pickle(
    history: History,
    file_path: Union[str, Path],
    extra_results: Optional[Dict] = None,
    default_filename: str = "results.pkl",
) -> None:
    """
    Save results from simulation to both pickle (.pkl) and JSON (.json) files in a single fixed file.
    """
    path = Path(file_path)

    # If given a directory, add default filename
    if path.is_dir():
        path = path / default_filename

    print(f"✅ Saving results to: {path}")

    # Make sure parent directory exists
    path.parent.mkdir(exist_ok=True, parents=True)

    # Combine history and extras
    data = {"history": history}
    if extra_results is not None:
        data.update(extra_results)

    # Save to Pickle
    with open(path, "wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # Save to JSON (readable)
    try:
        json_path = path.with_suffix(".json")

        import math

        def make_serializable(obj):
            if isinstance(obj, History):
                return obj.__dict__
            elif isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_serializable(i) for i in obj]
            elif isinstance(obj, float):
                return float(obj) if math.isfinite(obj) else 0.0
            else:
                return obj

        json_data = make_serializable(data)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2)

        print(f"✅ JSON version saved to: {json_path}")
    except Exception as e:
        print(f"⚠️ Failed to save JSON: {e}")





import flwr as fl
from typing import List, Tuple, Dict, Optional, Union
from flwr.common import EvaluateRes, FitRes, Scalar
from flwr.server.client_proxy import ClientProxy
from datetime import datetime

def ndarrays_to_byteparam(ckks_vectors: list[ts.CKKSVector]) -> fl.common.Parameters:
    """
    Convert a list of CKKSVector to serialized Flower Parameters.
    """
    serialized = [vec.serialize() for vec in ckks_vectors]
    return fl.common.ndarrays_to_parameters(serialized)


class BytesStrategy(fl.server.strategy.FedAvg):
    def __init__(self, context: fl.common.Context, run_config: Dict = None, **kwargs):
        super().__init__(**kwargs)
        self.context = context
        self.all_history = []

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_folder = Path("results") / f"run_{timestamp}"
        self.run_folder.mkdir(parents=True, exist_ok=True)

        self.run_config = run_config or {}
        with open(self.run_folder / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.run_config, f, indent=2)

    def aggregate_fit(self, server_round, results, failures):
        print("Starting encrypted aggregation")

        if failures:
            print(f"\u26a0\ufe0f  {len(failures)} client(s) failed.")
            for i, failure in enumerate(failures):
                print(f"  - Failure {i+1}: {repr(failure)}")

        all_encrypted = []
        for client, fit_res in results:
            client_chunks = []
            for serialized_chunk in fl.common.parameters_to_ndarrays(fit_res.parameters):
                ckks_vec = ts.ckks_vector_from(self.context, bytes(serialized_chunk))
                client_chunks.append(ckks_vec)
            all_encrypted.append(client_chunks)

        if not all_encrypted:
            print("\u274c No valid client updates received. Skipping round.")
            return None, {}

        num_chunks = len(all_encrypted[0])
        aggregated_chunks = []

        for idx in range(num_chunks):
            chunk_group = [client_chunks[idx] for client_chunks in all_encrypted]
            avg_chunk = chunk_group[0]
            for vec in chunk_group[1:]:
                avg_chunk += vec
            avg_chunk *= 1 / len(chunk_group)
            aggregated_chunks.append(avg_chunk)

        fit_times = [fit_res.metrics.get("fit_total_time", 0.0) for _, fit_res in results]
        avg_fit_time = sum(fit_times) / len(fit_times) if fit_times else 0.0

        losses = [fit_res.metrics.get("loss on local model", 0.0) for _, fit_res in results]
        accuracies = [fit_res.metrics.get("accuracy on personalized model", 0.0) for _, fit_res in results]
        bandwidth = [fit_res.metrics.get("sent_bytes", 0.0) for _, fit_res in results]
       

        avg_loss = sum(losses) / len(losses) if losses else 0.0
        avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0
        bandwidth_avg = sum(bandwidth) / len(bandwidth) if losses else 0.0
        

        print(f"\u23f1\ufe0f Round {server_round} average personalized loss: {avg_loss:.4f}")
        print(f"\u23f1\ufe0f Round {server_round} average personalized accuracy: {avg_accuracy:.4f}")
        print(f"\u23f1\ufe0f Round {server_round} average fit time: {avg_fit_time:.3f} s")

        new_params = ndarrays_to_byteparam(aggregated_chunks)
        round_metrics = {
            "round": server_round,
            "fit_total_time": avg_fit_time,
            "loss value on personalized model": avg_loss,
            "avg_accuracy on personalized model": avg_accuracy,
            "avg_bandwidth": bandwidth_avg,
        }

        self.all_history.append(round_metrics)

        save_results_as_pickle(
            history=self.all_history,
            file_path=self.run_folder / "all_rounds_history.json"
        )

        return new_params, round_metrics

    def configure_evaluate(
        self,
        server_round: int,
        parameters: fl.common.Parameters,
        client_manager: fl.server.client_manager.ClientManager,
    ) -> List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateIns]]:

        client_instructions = super().configure_evaluate(server_round, parameters, client_manager)
        updated_instructions = []
        for client, evaluate_ins in client_instructions:
            new_config = dict(evaluate_ins.config)
            new_config["server_round"] = server_round
            updated_ins = fl.common.EvaluateIns(evaluate_ins.parameters, new_config)
            updated_instructions.append((client, updated_ins))

        return updated_instructions

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:

        if not results:
            return None, {}
        aggregated_loss, _ = super().aggregate_evaluate(server_round, results, failures)

        examples = [r.num_examples for _, r in results]
        total_examples = sum(examples)
        accuracies = [r.metrics["accuracy"] * r.num_examples for _, r in results]
        eval_times = [r.metrics.get("eval_total_time", 0.0) for _, r in results]

        aggregated_accuracy = sum(accuracies) / total_examples
        avg_eval_time = sum(eval_times) / len(eval_times) if eval_times else 0.0

        eval_history = {
            "round": server_round,
            "aggregated_loss": float(aggregated_loss),
            "aggregated_accuracy": float(aggregated_accuracy),
            "avg_eval_time": avg_eval_time,
        }

        self.all_history.append(eval_history)

        save_results_as_pickle(
            history=self.all_history,
            file_path=self.run_folder / "all_rounds_history.json"
        )

        return float(aggregated_loss), {
            "accuracy": float(aggregated_accuracy),
            "eval_total_time": avg_eval_time,
        }


class CustomFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, run_config: Dict = None, **kwargs):
        super().__init__(**kwargs)
        self.all_history = []
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_folder = Path("results") / f"NO_HE_MODE_{timestamp}"
        self.run_folder.mkdir(parents=True, exist_ok=True)
        self.run_config = run_config or {}
        with open(self.run_folder / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.run_config, f, indent=2)

    def aggregate_fit(self, server_round, results, failures):
        result = super().aggregate_fit(server_round, results, failures)
        fit_times = [res.metrics.get("fit_total_time", 0.0) for _, res in results]
        avg_fit_time = sum(fit_times) / len(fit_times) if fit_times else 0.0
        losses = [fit_res.metrics.get("loss on local model", 0.0) for _, fit_res in results]
        accuracies = [fit_res.metrics.get("accuracy on personalized model", 0.0) for _, fit_res in results]
        bandwidth = [fit_res.metrics.get("sent_bytes", 0.0) for _, fit_res in results]
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0
        bandwidth_avg = sum(bandwidth) / len(bandwidth) if losses else 0.0
       
        round_metrics = {
            "round": server_round,
            "fit_total_time": avg_fit_time,
            "loss value on personalized model": avg_loss,
            "avg_accuracy on personalized model": avg_accuracy,
            "avg_bandwidth": bandwidth_avg,
        }


        self.all_history.append(round_metrics)
        save_results_as_pickle(
            history=self.all_history,
            file_path=self.run_folder / "all_rounds_history.json"
        )

        return result

    def aggregate_evaluate(self, server_round, results, failures):
        result = super().aggregate_evaluate(server_round, results, failures)
        eval_times = [r.metrics.get("eval_total_time", 0.0) for _, r in results]
        avg_eval_time = sum(eval_times) / len(eval_times) if eval_times else 0.0

        eval_metrics = {
            "round": server_round,
            "aggregated_loss": result[0],
            "aggregated_accuracy": result[1]["accuracy"],
            "avg_eval_time": avg_eval_time,
        }

        self.all_history.append(eval_metrics)
        save_results_as_pickle(
            history=self.all_history,
            file_path=self.run_folder / "all_rounds_history.json"
        )

        return result
    


from flwr.common import ndarrays_to_parameters
from flwr.server import ServerApp, ServerConfig, ServerAppComponents
from flwr.server.strategy import FedAvg
from flwr.server.history import History
import random

num_rounds = 2
num_clients = 3

def server_fn(context: Context):
    set_seed(42)
    model = Net(num_classes=10)
    plain_params = get_params(model)

    if use_he:
        ckks_chunks = encrypt_params(plain_params, shared_context, poly_modulus_degree)
        flat_encrypted = [chunk for param in ckks_chunks for chunk in param]
        global_model_init = ndarrays_to_parameters(flat_encrypted)

        strategy = BytesStrategy(
            context=shared_context,
            fraction_fit=1,
            fraction_evaluate=1,
            initial_parameters=global_model_init,
            evaluate_metrics_aggregation_fn=weighted_average,
            run_config={"coeff_mod_bit_sizes": coeff_mod_bit_sizes,"global_scale" : global_scale, "poly_modulus_degree" : poly_modulus_degree , "use_he" : use_he, "num_rounds": num_rounds , "num_clients": num_clients}
        )
    else:
        global_model_init = ndarrays_to_parameters(plain_params)

        strategy = CustomFedAvg(
            fraction_fit=1,
            fraction_evaluate=1,
            initial_parameters=global_model_init,
            evaluate_metrics_aggregation_fn=weighted_average,
            run_config={"use_he": use_he , "num_clients": num_clients, "num_rounds": num_rounds}
        )
        

    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)

# Create your ServerApp
server_app = ServerApp(server_fn=server_fn)

from flwr.simulation import run_simulation

run_simulation(
    server_app=server_app, client_app=client_app, num_supernodes=num_clients, backend_config={"num_cpus": 1},
)


