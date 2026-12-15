# %% [markdown]
# ## Fine_tuning method

# %%
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor, Normalize, Compose
from datasets import load_dataset
import numpy
import random
import ray
def get_femnist_dataloaders(mnist_dataset, batch_size: int):
    pytorch_transforms = Compose([ToTensor(), Normalize((0.1307,), (0.3081,))])

    def apply_transforms(batch):
        batch["image"] = [pytorch_transforms(img) for img in batch["image"]]
        return batch

    # Manually split into 80% train, 20% test
    split_dataset = mnist_dataset["train"].train_test_split(test_size=0.2, seed=42)

    mnist_train = split_dataset["train"].with_transform(apply_transforms)
    mnist_test = split_dataset["test"].with_transform(apply_transforms)

    def seed_worker(worker_id):
        numpy.random.seed(0)
        random.seed(0)

    g = torch.Generator()
    g.manual_seed(0)

    trainloader = DataLoader(mnist_train, batch_size=batch_size, worker_init_fn=seed_worker, generator=g)
    testloader = DataLoader(mnist_test, batch_size=batch_size, worker_init_fn=seed_worker, generator=g)

    return trainloader, testloader


# Download dataset
feminist = load_dataset("flwrlabs/femnist", download_mode="reuse_cache_if_exists")
# Split and update
feminist = feminist["train"].train_test_split(test_size=0.2, seed=42)

print(feminist)


# from datasets import load_dataset
# femnist = load_dataset("flwrlabs/femnist")
# labels = femnist['train']['character']
# print(f"Max label: {max(labels)}, Num classes: {len(set(labels))}")

# %%
import matplotlib.pyplot as plt
from collections import Counter


# construct histogram
all_labels = feminist["train"]["character"]
all_label_counts = Counter(all_labels)

# visualise histogram
bar = plt.bar(all_label_counts.keys(), all_label_counts.values())
_ = plt.bar_label(bar)

# plot formatting
_ = plt.xticks([label for label in all_label_counts.keys()])

# %%
import random
import numpy as np
from PIL import Image
import io


def visualise_n_random_examples(trainset_, n: int, verbose: bool = True):
    trainset_data = [
        Image.open(io.BytesIO(entry[0].as_py())) for entry in trainset_.data[0]
    ]
    idx = list(range(len(trainset_data)))
    random.shuffle(idx)
    idx = idx[:n]
    if verbose:
        print(f"will display images with idx: {idx}")

    # construct canvas
    num_cols = 8
    num_rows = int(np.ceil(len(idx) / num_cols))
    fig, axs = plt.subplots(figsize=(16, num_rows * 2), nrows=num_rows, ncols=num_cols)

    # display images on canvas
    for c_i, i in enumerate(idx):
        axs.flat[c_i].imshow(trainset_data[i], cmap="gray")

# %%
# visualise_n_random_examples(feminist["train"], n=32)

# %%
import torch.nn as nn
import torch.nn.functional as F
class Net(nn.Module):
     def __init__(self, num_classes: int) -> None:
         super(Net, self).__init__()
         self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)  # same padding
         self.pool = nn.MaxPool2d(2, 2)
         self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)  #same padding
         self.flatten_dim = 7 * 7 * 64
         self.fc1 = nn.Linear(self.flatten_dim, 2048)
         self.fc2 = nn.Linear(2048, num_classes)

     def forward(self, x: torch.Tensor) -> torch.Tensor:
         x = self.pool(F.relu(self.conv1(x)))  # -> [batch, 32, 14, 14]
         x = self.pool(F.relu(self.conv2(x)))  # -> [batch, 64, 7, 7]
         x = x.view(-1, self.flatten_dim)
         x = F.relu(self.fc1(x))
         x = self.fc2(x)
         return x

import torch.nn as nn
import torch.nn.functional as F

#class Net(nn.Module):
#    def __init__(self, num_classes: int) -> None:
#        super(Net, self).__init__()
#        self.conv1 = nn.Conv2d(1, 8, kernel_size=5, padding=2)    # 8 channels
#        self.pool = nn.MaxPool2d(2, 2)
#        self.conv2 = nn.Conv2d(8, 16, kernel_size=5, padding=2)   # 16 channels

#        self.flatten_dim = 7 * 7 * 16
#        self.fc1 = nn.Linear(self.flatten_dim, 48)                # 48 units
#        self.fc2 = nn.Linear(48, num_classes)

#    def forward(self, x):
#        x = self.pool(F.relu(self.conv1(x)))  # [batch, 8, 14, 14]
#        x = self.pool(F.relu(self.conv2(x)))  # [batch, 16, 7, 7]
#        x = x.view(-1, self.flatten_dim)
#        x = F.relu(self.fc1(x))
#        x = self.fc2(x)
#        return x



# %%
#model = Net(num_classes=62)
#
## Get all trainable parameters as NumPy arrays
#trainable_params = [p.detach().cpu().numpy() for p in model.parameters() if p.requires_grad]
#
## Calculate total number of trainable parameters
#total_params = sum(p.size for p in trainable_params)
#
## Calculate total bytes sent (bandwidth)
#sent_bytes = sum(p.nbytes for p in trainable_params)
#
#print(f"📦 Total trainable parameters: {total_params}")
#print(f"📡 Total bandwidth (bytes): {sent_bytes}")
#print(f"📡 Total bandwidth (MB): {sent_bytes / (1024**2):.2f} MB")
#
## %%
#model = Net(num_classes=62)  # Instantiate your model
#
#print("Layer-wise weight statistics:\n")

#for name, param in model.named_parameters():
#    if "weight" in name:
#        mean_val = param.data.mean().item()
#        min_val = param.data.min().item()
#        max_val = param.data.max().item()
#        print(f"{name}:\n  Mean = {mean_val:.6f}, Min = {min_val:.6f}, Max = {max_val:.6f}\n")

# %%
def train(net, trainloader, optimizer, device):
    """Train the network on the training set."""
    criterion = torch.nn.CrossEntropyLoss()
    net.to(device)
    net.train()
    for batch in trainloader:
        images, labels = batch["image"].to(device), batch["character"].to(device)
        optimizer.zero_grad()
        loss = criterion(net(images), labels)
        loss.backward()
        optimizer.step()


def test(net, testloader, device):
    """Validate the network on the entire test set."""
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    net.to(device)
    net.eval()
    with torch.no_grad():
        for batch in testloader:
            images, labels = batch["image"].to(device), batch["character"].to(device)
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
    model = Net(num_classes=62)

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



# testloader, trainloader = get_femnist_dataloaders(feminist, 32)
# run_centralised(trainloader, testloader, 5, lr=0.01, momentum=0.9)

# %%
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from flwr_datasets.partitioner import DirichletPartitioner
from flwr_datasets.partitioner import PathologicalPartitioner
from flwr_datasets.partitioner import NaturalIdPartitioner

NUM_PARTITIONS = 100

# partitioner = IidPartitioner(num_partitions=NUM_PARTITIONS)
# Let's partition the "train" split of the MNIST dataset
# The MNIST dataset will be downloaded if it hasn't been already
# fds = FederatedDataset(dataset="ylecun/mnist", partitioners={"train": partitioner})
# fds = FederatedDataset(
#     dataset="flwrlabs/femnist",
#     partitioners={"train": partitioner}
# )
# partition = fds.load_partition(partition_id=0)


dirichlet_partitioner = DirichletPartitioner(
    num_partitions=NUM_PARTITIONS, alpha=0.1, partition_by="writer_id"
)
fds = FederatedDataset(dataset="flwrlabs/femnist", partitioners={"train":dirichlet_partitioner})


# pathological_partitioner = PathologicalPartitioner(
#     num_partitions=10, partition_by="label", num_classes_per_partition=2
# )
# fds = FederatedDataset(dataset="ylecun/mnist", partitioners={"train":pathological_partitioner})




# naturalIID

# fds = FederatedDataset(
#     dataset="flwrlabs/femnist",
#     partitioners={"train": NaturalIdPartitioner(partition_by="writer_id")
#                     }
# )
# partition = fds.load_partition(partition_id=0)

# %%
feminist

# %%
# print(set(partition["character"])) 
# for i in range(205):  # Change range to your number of clients
#     partition = fds.load_partition(partition_id=i)
#     print(f"Client {i} has {len(partition)} samples")

# from collections import Counter

# for i in range(205):
#     partition = fds.load_partition(partition_id=i)
#     counter = Counter(partition["character"])
#     print(f"Client {i} label distribution: {counter}")



# Loop over a few partitions (clients)
# for i in range(100):  # limit to first 10 clients for readability
#     partition = fds.load_partition(i, split="train")
#     labels = partition["character"]
#     counter = Counter(labels)
#     print(f"\nClient {i} (writer_id={partition[0]['writer_id']})")
#     print(f" Total samples: {len(labels)}")
#     for label, count in sorted(counter.items()):
#         print(f"  Character {label}: {count} samples")

# %%
# good_clients = []
# good_partition_ids = []
# max_clients =205  # Adjust based on dataset size

# for pid in range(max_clients):
#     try:
#         partition = fds.load_partition(partition_id=pid)
#         data = partition  # FIXED this line

#         writer_id = data["writer_id"][0]
#         characters = data["character"]
#         total_samples = len(characters)
#         unique_chars = len(set(characters))

#         if total_samples >= 400 and unique_chars >= 5:
#             print(f"✅ Writer {writer_id} has {total_samples} samples and {unique_chars} unique characters.")
#             good_clients.append(writer_id)
#             good_partition_ids.append(pid)
#         else:
#             print(f"❌ Writer {writer_id} skipped — {total_samples} samples, {unique_chars} classes")

#     except Exception as e:
#         print(f"[!] Partition {pid} error: {e}")
#         continue

# print("\n✅ Good clients:", good_clients)
# print(good_clients)


# good_clients = set(good_clients)  # faster lookup
# good_partition_ids = set(good_partition_ids)
# train_ds = feminist["train"]
# test_ds = feminist["test"]
# feminist['train'] = train_ds.filter(lambda x: x["writer_id"] in good_clients)
# feminist['test'] = test_ds.filter(lambda x: x["writer_id"] in good_clients)





# %%
# feminist


# feminist.save_to_disk("FEMNIST_good_client")

# %%


# %%
import tenseal as ts
import flwr as fl
import random
import numpy as np
poly_modulus_degree= 8192
coeff_mod_bit_sizes=[60,40,60]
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
# use_he = False
use_he = True


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For cudnn backend — makes things deterministic 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



# %%
def encrypt_params(params, context, poly_modulus_degree):
    chunk_size = poly_modulus_degree // 2
    all_params = np.concatenate([p.flatten() for p in params])
    chunks = torch.split(torch.from_numpy(all_params), chunk_size)
    # print(all_params.size)
    encrypted_chunks = []
    for i, chunk in enumerate(chunks):
        enc_vec = ts.ckks_vector(context, chunk.tolist())
        encrypted_chunks.append(enc_vec.serialize())
        # print(f"🔒 Encrypted Chunk {i+1}/{len(chunks)} — size: {len(chunk)}")

    plain_size_bytes = all_params.nbytes

    # ✅ Calculate encrypted size in bytes
    encrypted_size_bytes = sum(len(chunk) for chunk in encrypted_chunks)

    # ✅ Print both sizes in KB (optional)
    # print(f"\n📦 Plaintext size: {plain_size_bytes / 1024:.2f} KB")
    # print(f"🛡️ Encrypted size: {encrypted_size_bytes / 1024:.2f} KB")
    # print(f"📊 Overhead: {(encrypted_size_bytes / plain_size_bytes):.2f}x\n")

    return encrypted_chunks
import torch
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())
print("Device name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU found")
import numpy as np
import tenseal as ts

def decrypt_params(flat_enc_list, context, model):
    decrypted_params = []
    state_dict_keys = list(model.state_dict().keys())

    # Step 1: Decrypt all chunks
    flat_decrypted = []
    for i, serialized_vec in enumerate(flat_enc_list):
        ckks_vec = ts.ckks_vector_from(context, serialized_vec)
        flat_decrypted.extend(ckks_vec.decrypt())

    # ✅ Check total size
    total_params = sum(np.prod(p.shape) for p in model.parameters()) 
    assert len(flat_decrypted) >= total_params, (
        f"Decrypted total: {len(flat_decrypted)}, expected: {total_params}"
    )

    # Step 2: Rebuild each param
    offset = 0
    for key in state_dict_keys:
        shape = model.state_dict()[key].shape
        size = np.prod(shape)
        param_values = flat_decrypted[offset : offset + size]
        offset += size
        param_array = np.array(param_values, dtype=np.float32).reshape(shape)
        decrypted_params.append(param_array)

    return decrypted_params

# %%
import flwr as fl
from typing import List, Tuple, Dict, Optional, Union
from flwr.common import EvaluateRes, FitRes, Scalar
from flwr.server.client_proxy import ClientProxy
from datetime import datetime
from pathlib import Path
import json
import pickle
import os

def save_model_as_json(
    file_path: Union[str, Path],
    client_id: str,
    history: Optional[Dict] = None,
    extra_results: Optional[Dict] = None,
    default_filename: str = "results.json",
) -> None:
    path = Path(file_path)
    if path.is_dir():
        path = path / default_filename
    path.parent.mkdir(parents=True, exist_ok=True)

    # Always initialize as empty first
    existing_data = {}

    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
        except json.JSONDecodeError:
            print("⚠️ model_dump.json is broken. Starting fresh.")

    # Prepare this client's data
    data = {}
    if history is not None:
        data["history"] = history
    if extra_results is not None:
        data.update(extra_results)

    def make_serializable(obj):
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        elif isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(i) for i in obj]
        else:
            return obj

    json_data = make_serializable(data)

    # Save under client_id key
    existing_data[f"client_{client_id}"] = json_data

    # Save back to file
    with open(path, "w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=2)

    print(f"✅ JSON updated with client {client_id} data at: {path}")
import torch
import numpy as np
from collections import OrderedDict
from typing import Dict, Tuple
import torch 
from flwr.common import NDArrays, Scalar
from flwr.client import NumPyClient
import sys
import time
import os

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, trainloader, valloader,context) -> None:
        super().__init__()

        self.trainloader = trainloader
        self.valloader = valloader
        self.model = Net(num_classes=62)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.context = context
        self.last_fit_total_time = 0
        #print("====== GPU DEBUG INFO ======")
        #print("CUDA available:", torch.cuda.is_available())
        #print("Device count:", torch.cuda.device_count())
        #print("Device name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU found")
        #print(f"[Client] Using device: {self.device}")
        #print("=============================")
        #print(f"[Client] Using device: {self.device}")
    def fit(self, parameters, config):
        print("==This is fit method==")
        start_total = time.time()
        server_round = config.get("server_round", -1)
        if use_he:
            # === HE mode ===
            start_decrypt = time.time()
            enc_param_list = [bytes(ndarray) for ndarray in parameters]
            decrypted_params = decrypt_params(enc_param_list, self.context, self.model)
            end_decrypt = time.time()
            # print("== Decrypted parameter data types ==")
            # for i, param in enumerate(decrypted_params):
            #     print(f"Param {i}: type={type(param)}, dtype={param.dtype}, shape={param.shape}")
            
            for param_tensor, decrypted_np in zip(self.model.parameters(), decrypted_params):
                param_tensor.data = torch.from_numpy(decrypted_np).to(self.device)
        else:
            # === Plaintext mode ===
            set_params(self.model, parameters)
        initial_params = [param_tensor.detach().cpu().numpy() for param_tensor in self.model.parameters()]
        pretrain_stats = {}
        for i, weight in enumerate(initial_params):
            pretrain_stats[f"layer_{i}"] = {
                "min": float(weight.min()),
                "max": float(weight.max()),
                "mean": float(weight.mean()),
                "shape": weight.shape
            }
        #  measure on global before training
        loss_global, acc_global = test(self.model, self.valloader, self.device)
        start_train = time.time()
        optim = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
        train(self.model, self.trainloader, optim, self.device)
        # measure on local model
        loss_personalized, acc_personalized = test(self.model, self.valloader, self.device)
        end_train = time.time()

        updated_params = [param_tensor.detach().cpu().numpy() for param_tensor in self.model.parameters()]
        # Extract per-layer stats
        weight_stats = {}
        for i, weight in enumerate(updated_params):
            weight_stats[f"layer_{i}"] = {
                "min": float(weight.min()),
                "max": float(weight.max()),
                "mean": float(weight.mean()),
                "shape": weight.shape
            }

        # Store full weights too (optional — very large!)
        # weights_dump = {f"layer_{i}": weight for i, weight in enumerate(updated_params)}

        client_id = os.environ.get("CLIENT_ID", f"{os.getpid()}")  # Fallback to PID if no CLIENT_ID

        save_model_as_json(
            file_path="model_dump.json",
            client_id=client_id,
            history={},
            extra_results={
                "weight_stats before training": pretrain_stats,
                "weight_stats after training": weight_stats,
            }
        )

        if use_he:
            start_encrypt = time.time()
            encrypted_chunks = encrypt_params(updated_params, self.context, poly_modulus_degree)
            encrypted_bytes_list = encrypted_chunks  # Already List[bytes]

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
                "sent_bytes": sent_bytes,
                "loss on local model": loss_personalized,
                "accuracy on personalized model": acc_personalized,
                "loss on global model before traning": loss_global,
                "accuracy on global model": acc_global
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
                "sent_bytes": sent_bytes,
                "loss on local model": loss_personalized,
                "accuracy on personalized model": acc_personalized,
                "loss on global model before traning": loss_global,
                "accuracy on global model": acc_global
            }

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]):
        #print("==This is evaluate method==")
        server_round = config.get("server_round", -1) 
        
        start_eval = time.time()
        if use_he:
            # print(f"== Evaluation at Round {server_round} ==")
            flat_enc_params = [bytes(ndarray) for ndarray in parameters]
            received_bytes = sum(len(chunk) for chunk in flat_enc_params)
            decrypted_params = decrypt_params(flat_enc_params, self.context, self.model)
            for param_tensor, decrypted_np in zip(self.model.parameters(), decrypted_params):
                param_tensor.data = torch.from_numpy(decrypted_np).to(self.device)
        else:
            set_params(self.model, parameters)
            received_bytes = sum(p.nbytes for p in parameters)
            
        loss, accuracy = test(self.model, self.valloader, self.device)
        end_eval = time.time()
        #print(f"⏱️ Total evaluate() time: {end_eval - start_eval:.3f} s")

        metrics = {
            "accuracy": float(accuracy),
            "eval_total_time": end_eval - start_eval,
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

# %%
from flwr.common import Context
from flwr.client import ClientApp
import ray   
import random

# def subsample_partition(partition, max_examples=400):
#     indices = random.sample(range(len(partition)), min(len(partition), max_examples))
#     return partition.select(indices)
def client_fn(context: Context) -> fl.client.Client:
    """Returns a FlowerClient containing its data partition."""

    partition_id = int(context.node_config["partition-id"])
    partition = fds.load_partition(partition_id, "train")
    # partition into train/validation
    partition_train_val = partition.train_test_split(test_size=0.1, seed=42)
    # print(f"Client {partition_id} has {len(partition_train_val['train'])} training examples and {len(partition_train_val['test'])}")

    # Let's use the function defined earlier to construct the dataloaders
    # and apply the dataset transformations
    trainloader, testloader = get_femnist_dataloaders(partition_train_val, batch_size=128)
    context = ts.context_from(client_context)

    return FlowerClient(trainloader=trainloader, valloader=testloader,context=context).to_client()
# def client_fn(context: Context) -> fl.client.Client:
#     """Returns a FlowerClient containing its subsampled data partition."""

#     partition_id = int(context.node_config["partition-id"])
#     partition = fds.load_partition(partition_id, "train")
    
#     # 🔻 Subsample to simulate NaturalID-like size
#     partition = subsample_partition(partition, max_examples=400)

#     # partition into train/validation
#     partition_train_val = partition.train_test_split(test_size=0.1, seed=42)
#     print(f"Client {partition_id} has {len(partition_train_val['train'])} training examples and {len(partition_train_val['test'])} validation examples")

#     trainloader, testloader = get_femnist_dataloaders(partition_train_val, batch_size=32)
#     context = ts.context_from(client_context)

#     return FlowerClient(trainloader=trainloader, valloader=testloader, context=context).to_client()



# Concstruct the ClientApp passing the client generation function
client_app = ClientApp(client_fn=client_fn)

# %%
from typing import List
from flwr.common import Metrics


# Define metric aggregation function
def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    # Multiply accuracy of each client by number of examples used
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]

    # Aggregate and return custom metric (weighted average)
    return {"accuracy": sum(accuracies) / sum(examples)}

# %%


def save_results_as_pickle(
    history,
    file_path: Union[str, Path],
    extra_results: Optional[Dict] = None,
    default_filename: str = "results.pkl",
) -> None:
    path = Path(file_path)

    if path.is_dir():
        path = path / default_filename

    print(f"\u2705 Saving results to: {path}")

    path.parent.mkdir(exist_ok=True, parents=True)

    data = {"history": history}
    if extra_results is not None:
        data.update(extra_results)

    with open(path, "wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

    try:
        json_path = path.with_suffix(".json")

        def make_serializable(obj):
            if hasattr(obj, '__dict__'):
                return obj.__dict__
            elif isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [make_serializable(i) for i in obj]
            else:
                return obj

        json_data = make_serializable(data)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2)

        print(f"\u2705 JSON version saved to: {json_path}")
    except Exception as e:
        print(f"\u26a0\ufe0f Failed to save JSON: {e}")

# %%
import flwr as fl
from typing import List, Tuple, Dict, Optional, Union
from flwr.common import EvaluateRes, FitRes, Scalar
from flwr.server.client_proxy import ClientProxy


def ndarrays_to_byteparam(ckks_vectors: List[ts.CKKSVector]) -> fl.common.Parameters:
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

        # timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_folder = Path("results_FMNIST") / f"run_{coeff_mod_bit_sizes}"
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
        num_examples_list = [fit_res.num_examples for _, fit_res in results]
        total_examples = sum(num_examples_list)
        for idx in range(num_chunks):
            weighted_sum = None
            for (client_chunks, num_examples) in zip(all_encrypted, num_examples_list):
                weight = num_examples / total_examples
                chunk = client_chunks[idx]
                weighted_chunk = chunk * weight
                if weighted_sum is None:
                    weighted_sum = weighted_chunk
                else:
                    weighted_sum += weighted_chunk
            aggregated_chunks.append(weighted_sum)

        fit_times = [fit_res.metrics.get("fit_total_time", 0.0) for _, fit_res in results]
        avg_fit_time = sum(fit_times) / len(fit_times) if fit_times else 0.0

        losses = [fit_res.metrics.get("loss on local model", 0.0) for _, fit_res in results]
        accuracies = [fit_res.metrics.get("accuracy on personalized model", 0.0) for _, fit_res in results]
        bandwidth = [fit_res.metrics.get("sent_bytes", 0.0) for _, fit_res in results]
        glo_loss = [fit_res.metrics.get("loss on global model before traning", 0.0) for _, fit_res in results]
        glo_accuracies = [fit_res.metrics.get("accuracy on global model", 0.0) for _, fit_res in results]

        avg_loss = sum(losses) / len(losses) if losses else 0.0
        avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0
        bandwidth_avg = sum(bandwidth) / len(bandwidth) if losses else 0.0
        g_loss = sum(glo_loss) / len(glo_loss) if losses else 0.0
        g_acc = sum(glo_accuracies) / len(glo_accuracies) if losses else 0.0

        # print(f"\u23f1\ufe0f Round {server_round} average personalized loss: {avg_loss:.4f}")
        # print(f"\u23f1\ufe0f Round {server_round} average personalized accuracy: {avg_accuracy:.4f}")
        print(f"\u23f1\ufe0f Round {server_round} average fit time: {avg_fit_time:.3f} s")

        new_params = ndarrays_to_byteparam(aggregated_chunks)
        aggregated_model_size = sum(len(param) for param in new_params.tensors)
        round_metrics = {
            "round": server_round,
            "fit_total_time": avg_fit_time,
            "loss value on personalized model": avg_loss,
            "aggregated_global_model_bytes": aggregated_model_size,
            "avg_accuracy on personalized model": avg_accuracy,
            "avg_bandwidth from client": bandwidth_avg,
            "loss value before local training": g_loss,
            "accuracy on global model before training": g_acc,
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

# %%
class CustomFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, run_config: Dict = None, **kwargs):
        super().__init__(**kwargs)
        self.all_history = []
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_folder = RUN_FOLDER
        self.run_folder.mkdir(parents=True, exist_ok=True)
        self.run_config = run_config or {}
        with open(self.run_folder / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.run_config, f, indent=2)

    def aggregate_fit(self, server_round, results, failures):
        result = super().aggregate_fit(server_round, results, failures)
        aggregated_parameters = result[0]
        aggregated_model_size = sum(len(tensor) for tensor in aggregated_parameters.tensors)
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
            "global_model_bytes": aggregated_model_size,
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

# %%
from flwr.common import ndarrays_to_parameters
from flwr.server import ServerApp, ServerConfig, ServerAppComponents
from flwr.server.strategy import FedAvg
from flwr.server.history import History
import random

set_seed(42)
num_rounds = 5
# num_clients = 5
# real devices measurement
num_clients = 5


def server_fn(context: Context):
    set_seed(42)
    model = Net(num_classes=62)
    plain_params = get_params(model)

    if use_he:
        ckks_chunks = encrypt_params(plain_params, shared_context, poly_modulus_degree)
        # flat_encrypted = [chunk for param in ckks_chunks for chunk in param]
        flat_encrypted = ckks_chunks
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
# Create your ServerApp

# %%
from flwr.simulation import run_simulation
import ray
ray.init(num_gpus=1) 

#run_simulation(
#    server_app=server_app, client_app=client_app, num_supernodes=num_clients, backend_config={"num_gpus": 1},
#)
#

run_simulation(
    server_app=server_app,
    client_app=client_app,
    num_supernodes=num_clients,  # or however many you use
    backend_name="ray",
    backend_config={
        "init_args": {"num_gpus": 1},  # Let Ray know how many GPUs exist
        "client_resources": {"num_cpus": 1,"num_gpus": 1},  # Let Flower give each client 1 GPU
       "num_actors": num_clients,
        },
    verbose_logging=True
    )

