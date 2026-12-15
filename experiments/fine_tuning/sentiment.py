import os
# %% [markdown]
# ## Fine_tuning method

# %%
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor, Normalize, Compose
from datasets import load_dataset
import numpy
import random
import argparse
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
import numpy as np
import random
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()

# ALL arguments together here at the TOP
parser.add_argument("--poly", type=int, default=8192)
parser.add_argument("--he", type=lambda x: x.lower() == "true", default=True)
parser.add_argument("--middle_prime", type=int, default=40)
parser.add_argument("--outer", type=int, default=60)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--float_16", type=lambda x: x.lower() == "true", default=False)
parser.add_argument("--device", type=str, default="gpu")
parser.add_argument(
    "--results_base",
    type=str,
    default=os.environ.get("PFL_RESULTS_BASE", "./results"),
    help="Base path for storing results (default: $PFL_RESULTS_BASE or ./results)"
)
parser.add_argument(
    "--exp_name",
    type=str,
    default="round20_experiments",
    help="Experiment folder name (e.g. round20_experiments, round5_test)"
)
parser.add_argument(
    "--embs_path",
    type=str,
    default="../embs.json",
    help="Path to embs.json file"
)
parser.add_argument("--num_rounds", type=int, default=60,
                    help="Number of federated rounds")
args = parser.parse_args()  # ← parse ONCE here

# Now these work!
poly_modulus_degree = args.poly
use_he = args.he
middle_prime = args.middle_prime
outer = args.outer
seed = args.seed



def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def get_mnist_dataloaders(mnist_dataset,batch_size: int):
    
    dataset = load_dataset("sentiment140")
    # Shuffle and split into train/test manually (e.g., 90/10 split)
    dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)
    train_data = dataset["train"]
    test_data = dataset["test"]

    # OPTIONAL: print one sample to verify
    print("Example sample:", train_data[0])

    # Set up deterministic loading
    g = torch.Generator()
    g.manual_seed(0)

    # Create PyTorch dataloaders
    trainloader = DataLoader(train_data, batch_size=batch_size, worker_init_fn=seed_worker, generator=g)
    testloader = DataLoader(test_data, batch_size=batch_size, worker_init_fn=seed_worker, generator=g)
    print(trainloader.dataset)
    print(testloader.dataset)
    return trainloader, testloader


sentiment = load_dataset("sentiment140")

# %%
print(set(sentiment['train']['sentiment']))
# sentiment

# %%
# sentiment
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
# class Net(nn.Module):
#     def __init__(self, input_dim, num_classes):
#         super(Net, self).__init__()
#         self.fc1 = nn.Linear(input_dim, 128)
#         self.relu = nn.ReLU()
#         self.fc2 = nn.Linear(128, num_classes)

#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.relu(x)
#         return self.fc2(x)
class Net(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super(Net, self).__init__()

        self.embedding = nn.Embedding(vocab_size + 1, embed_dim)

        self.conv1 = nn.Conv1d(embed_dim, 32, kernel_size=3)
        self.pool1 = nn.MaxPool1d(3)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=3)
        self.pool2 = nn.MaxPool1d(3)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3)

        self.global_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: (batch_size, T)
        x = self.embedding(x)          # (B, T, D)
        x = x.permute(0, 2, 1)         # (B, D, T) ← required for Conv1d

        x = F.relu(self.conv1(x))
        x = self.pool1(x)

        x = F.relu(self.conv2(x))
        x = self.pool2(x)

        x = F.relu(self.conv3(x))

        x = self.global_pool(x)        # (B, 128, 1)
        x = x.squeeze(-1)              # (B, 128)

        return self.fc(x)

# from datasets import load_dataset
# labels = sentiment['train']
# print(f"Max label: {max(labels)}, Num classes: {len(set(labels))}")

# print(sentiment['train'][0])

# # Check if 'output' exists before accessing it
# if 'output' in sentiment['train'].features:
#     labels = sentiment['train']['output']
#     print(f"\nMax label: {max(labels)}, Num classes: {len(set(labels))}")
# else:
#     print("\nKey 'output' not found. Available keys are:")
#     print(sentiment['train'].features)

# %%
# import matplotlib.pyplot as plt
# from collections import Counter


# # construct histogram
# all_labels = sentiment["train"]['text']
# all_label_counts = Counter(all_labels)

# # visualise histogram
# bar = plt.bar(all_label_counts.keys(), all_label_counts.values())
# _ = plt.bar_label(bar)

# # plot formatting
# _ = plt.xticks([label for label in all_label_counts.keys()])

# %%
# import random
# import numpy as np
# from PIL import Image
# import io


# def visualise_n_random_examples(trainset_, n: int, verbose: bool = True):
#     trainset_data = [
#         Image.open(io.BytesIO(entry[0].as_py())) for entry in trainset_.data[0]
#     ]
#     idx = list(range(len(trainset_data)))
#     random.shuffle(idx)
#     idx = idx[:n]
#     if verbose:
#         print(f"will display images with idx: {idx}")

#     # construct canvas
#     num_cols = 8
#     num_rows = int(np.ceil(len(idx) / num_cols))
#     fig, axs = plt.subplots(figsize=(16, num_rows * 2), nrows=num_rows, ncols=num_cols)

#     # display images on canvas
#     for c_i, i in enumerate(idx):
#         axs.flat[c_i].imshow(trainset_data[i], cmap="gray")

# %%
# %%
from datasets import load_dataset
import numpy as np
from collections import Counter
import json
import re
import json
import numpy as np
import torch
import torch.nn as nn

# ------------------------
# Utils from LEAF

def split_line(line):
    return re.findall(r"[\w']+|[.,!?;]", line)
# in case we use this
def bag_of_words(line, vocab):
    bag = [0] * len(vocab)
    words = split_line(line)
    for w in words:
        if w in vocab:
            bag[vocab[w]] += 1
    return bag

def get_word_emb_arr(path):
    with open(path, 'r') as inf:
        embs = json.load(inf)
    vocab = embs['vocab']
    word_emb_arr = np.array(embs['emba'], dtype=np.float32)
    indd = {word: i for i, word in enumerate(vocab)}
    vocab = indd  
    return word_emb_arr, indd, vocab

word_emb_arr, indd, vocab = get_word_emb_arr(args.embs_path)
vocab_size = len(vocab)
print("vocab_size:", len(vocab))

# def embed_average(text, vocab, vectors):
#     words = split_line(text)
#     embeds = [vectors[vocab[word]] for word in words if word in vocab]
#     return np.mean(embeds, axis=0) if embeds else vectors[-1]


# def tokenize_text(text, vocab, max_length=100):
#     """Convert text to token indices"""
#     words = split_line(text.lower())
#     tokens = [vocab.get(word, 0) for word in words]  # 0 for unknown words
    
#     # Pad or truncate to max_length
#     if len(tokens) < max_length:
#         tokens = tokens + [0] * (max_length - len(tokens))
#     else:
#         tokens = tokens[:max_length]
    
#     return tokens

# def preprocess_batch(batch, vocab, vectors):
#     texts = batch["text"]
#     labels = batch["sentiment"]
#     features = np.array([embed_average(t, vocab, vectors) for t in texts], dtype=np.float32)
#     features = torch.from_numpy(features)
#     labels = torch.tensor([0 if l == 0 else 1 for l in labels], dtype=torch.long)
#     return features, labels
def tokenize_text(text, vocab, max_length=100):
    words = split_line(text.lower())
    tokens = [vocab.get(w, 0) for w in words]

    if len(tokens) < max_length:
        tokens += [0] * (max_length - len(tokens))
    else:
        tokens = tokens[:max_length]

    return tokens


def preprocess_batch(batch, vocab):
    texts = batch["text"]
    labels = batch["sentiment"]

    features = torch.tensor(
        [tokenize_text(t, vocab) for t in texts],
        dtype=torch.long
    )

    labels = torch.tensor((np.array(labels) == 4).astype(int), dtype=torch.long)

    return features, labels


def train(net, trainloader, optimizer, device):
    criterion = nn.CrossEntropyLoss()
    net.to(device)
    if args.float_16:
        net.half()
    net.train()
    for batch in trainloader:
        features, labels = preprocess_batch(batch, vocab)
        if args.float_16:
            features = features.to(device).half()
        else:
            features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = net(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step() 

def test(net, testloader, device):
    criterion = nn.CrossEntropyLoss()
    correct, total_loss = 0, 0.0
    net.to(device)
    if args.float_16:
        net.half()
    net.eval()
    with torch.no_grad():
        for batch in testloader:
            features, labels = preprocess_batch(batch, vocab)
            if args.float_16:
                features = features.to(device).half()
            else:
                features = features.to(device)
            labels = labels.to(device).long()
            outputs = net(features)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    average_loss = total_loss / len(testloader.dataset)
    return average_loss, accuracy


# def run_centralised(trainloader, testloader, epochs: int, lr: float = 0.01, momentum: float = 0.9):
#     model = Net(input_dim=300, num_classes=2)
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     model.to(device)
#     optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
#     for e in range(epochs):
#         print(f"Training epoch {e} ...")
#         train(model, trainloader, optimizer, device)
        
#         # Evaluate after each epoch
#         loss, accuracy = test(model, testloader, device)
#         print(f"Epoch {e}: loss = {loss}, accuracy = {accuracy}")


# # This should be defined somewhere or passed in
# testloader, trainloader = get_mnist_dataloaders(sentiment, 32)
# run_centralised(trainloader, testloader, 10, lr=0.01, momentum=0.9)

    

# %%
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from flwr_datasets.partitioner import DirichletPartitioner
from flwr_datasets.partitioner import PathologicalPartitioner
from flwr_datasets.partitioner import NaturalIdPartitioner

from datasets import DatasetDict

# def preprocessor(dataset_dict: DatasetDict) -> DatasetDict:
#     return dataset_dict.map(process, remove_columns=dataset_dict["train"].column_names)
# def preprocessor(dataset_dict: DatasetDict) -> DatasetDict:
#     return DatasetDict({
#         split: dataset.map(process, remove_columns=dataset.column_names)
#         for split, dataset in dataset_dict.items()
#     })

NUM_PARTITIONS = 100


partitioner = IidPartitioner(num_partitions=NUM_PARTITIONS)
# # Let's partition the "train" split of the MNIST dataset
# # The MNIST dataset will be downloaded if it hasn't been already
# # fds = FederatedDataset(dataset="ylecun/mnist", partitioners={"train": partitioner})
# fds = FederatedDataset(
#     dataset="sentiment140",
#     partitioners={"train": partitioner},
#     preprocessor=preprocessor  # <--- this is now valid

# )

# partitioner = IidPartitioner(num_partitions=NUM_PARTITIONS)
# Let's partition the "train" split of the MNIST dataset
# The MNIST dataset will be downloaded if it hasn't been already
# fds = FederatedDataset(dataset="ylecun/mnist", partitioners={"train": partitioner})
fds = FederatedDataset(
    dataset="sentiment140",
    partitioners={"train": partitioner}  # <--- this is now valid
)
    
# partition = fds.load_partition(partition_id=0)
# print(partition)
# print(partition[0])  
# print(partition[1])
# print(partition.features)

# dirichlet_partitioner = DirichletPartitioner(
#     num_partitions=10, alpha=0.1, partition_by="sentiment"
# )
# fds = FederatedDataset(dataset="sentiment140",
    # partitioners={"train": dirichlet_partitioner})

# pathological_partitioner = PathologicalPartitioner(
#     num_partitions=10, partition_by="user" # num_classes_per_partition=1
# )
# fds = FederatedDataset(dataset="sentiment140",
#     partitioners={"train": pathological_partitioner})

# partitioner = NaturalIdPartitioner(
#     partition_by="user"
# )

# fds = FederatedDataset(
#     dataset="sentiment140",
#     partitioners={"train": partitioner}
# )

# partition = fds.load_partition(partition_id=0)
# print(partition)




# %%
# print(len(partition['text']))

# %%
import tenseal as ts
import flwr as fl
import random
import numpy as np

import tenseal as ts
import flwr as fl
import random
import numpy as np



coeff_mod_bit_sizes = [outer, middle_prime, outer] 
global_scale = 2**middle_prime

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
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For cudnn backend — makes things deterministic 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

BASE_RESULTS_PATH = Path(args.results_base) / args.exp_name / f"fine_tuning/results_sentiment_full_experiment_{args.seed}"

if use_he:
    if args.float_16:
        RUN_FOLDER = BASE_RESULTS_PATH / f"run_{coeff_mod_bit_sizes}__float16"
    else:
        RUN_FOLDER = BASE_RESULTS_PATH / f"run_{coeff_mod_bit_sizes}"
else:
    if args.float_16:
        RUN_FOLDER = BASE_RESULTS_PATH / "NO_HE_MODE_FLOAT16"
    else:
        RUN_FOLDER = BASE_RESULTS_PATH / "NO_HE_MODE_NO_FLOAT16"

# Create the base folder
RUN_FOLDER.mkdir(parents=True, exist_ok=True)

print(f"📁 Results will be saved to: {RUN_FOLDER}")

# %%
def encrypt_params(params, context, poly_modulus_degree):
    chunk_size = poly_modulus_degree // 2
    all_params = np.concatenate([p.flatten() for p in params])
    chunks = torch.split(torch.from_numpy(all_params), chunk_size)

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
        if args.float_16:
            param_array = np.array(param_values, dtype=np.float16).reshape(shape)
        else:
            param_array = np.array(param_values, dtype=np.float32).reshape(shape)
        print(f"{key}: {param_array.dtype}")
        decrypted_params.append(param_array)

    return decrypted_params

# %%
from typing import List, Tuple, Dict, Optional, Union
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
from collections import OrderedDict
from typing import Dict, Tuple
import torch 
from flwr.common import NDArrays, Scalar
from flwr.client import NumPyClient
import sys
import time
import os
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, trainloader, valloader,context,partition_id) -> None:
        super().__init__()

        self.trainloader = trainloader
        self.valloader = valloader
        if args.device.lower() == "cpu":
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.float_16:
            self.model = Net(vocab_size=vocab_size, embed_dim=20, num_classes=2).to(self.device).half()
        else:
            self.model = Net(vocab_size=vocab_size, embed_dim=20, num_classes=2)
        self.context = context
        self.last_fit_total_time = 0
        self.partition = partition_id 
        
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
        #  measure on global before training
        initial_params = [param_tensor.detach().cpu().numpy() for param_tensor in self.model.parameters()]
        global_weights = {f"layer_{i}": weight.tolist() for i, weight in enumerate(initial_params)}

        pretrain_stats = {}
        for i, weight in enumerate(initial_params):
            pretrain_stats[f"layer_{i}"] = {
                "min": float(weight.min()),
                "max": float(weight.max()),
                "mean": float(weight.mean()),
                # "shape": weight.shape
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

        # ✅ ADD HERE
        has_nan = any(np.isnan(p).any() or np.isinf(p).any() for p in updated_params)
        if has_nan:
            print(f"⚠️ NaN detected at round {server_round} client {self.partition} — falling back to pre-train params")
            updated_params = initial_params
        # Extract per-layer stats
        weight_stats = {}
        for i, weight in enumerate(updated_params):
            weight_stats[f"layer_{i}"] = {
                "min": float(weight.min()),
                "max": float(weight.max()),
                "mean": float(weight.mean()),
                # "shape": weight.shape
            }
        round_folder = RUN_FOLDER / "model_in_each_round" / f"round{server_round}"
        round_folder.mkdir(parents=True, exist_ok=True)

        # 2️⃣ Save global model (before training)
        global_file_path = round_folder/"global stat"/ f"client{self.partition}.json"
        save_model_as_json(
            file_path=global_file_path,
            client_id=self.partition,
            history=None,
            extra_results={
                "model_type": "global",
                "round": server_round,
                "weight_stats": pretrain_stats,
                # "weights": global_weights
            }
        )
        # 3️⃣ Save local/personalized model (after training)
        local_file_path = round_folder/"local stat"/ f"client{self.partition}.json"
        save_model_as_json(
            file_path=local_file_path,
            client_id=self.partition,
            history=None,
            extra_results={
                "model_type": "local",
                "round": server_round,
                "weight_stats": weight_stats,
                # "weights": {f"layer_{i}": w.tolist() for i, w in enumerate(updated_params)}
            }
        ) 
        
        if server_round <= 10 or server_round % 10 == 0:
            global_model_file = round_folder / f"global_client{self.partition}.pt" 
            torch.save(self.model.state_dict(), global_model_file)

            local_model_file = round_folder / f"local_client{self.partition}.pt"
            torch.save(self.model.state_dict(), local_model_file)

        global_file_path.parent.mkdir(parents=True, exist_ok=True)
        local_file_path.parent.mkdir(parents=True, exist_ok=True)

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
                "training time": end_train - start_train,
                "encryption time": end_encrypt - start_encrypt,
                "decryption time": end_decrypt - start_decrypt,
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
                "training time": end_train - start_train,
                "sent_bytes": sent_bytes,
                "loss on local model": loss_personalized,
                "accuracy on personalized model": acc_personalized,
                "loss on global model before traning": loss_global,
                "accuracy on global model": acc_global
            }

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]):
        print("==This is evaluate method==")
        server_round = config.get("server_round", -1) 
        
        start_eval = time.time()
        if use_he:
            print(f"== Evaluation at Round {server_round} ==")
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
        print(f"⏱️ Total evaluate() time: {end_eval - start_eval:.3f} s")

        metrics = {
            "accuracy": float(accuracy),
            "eval_total_time": end_eval - start_eval,
        }
        # if self.last_fit_total_time is not None:
        #     metrics["fit_total_time"] = self.last_fit_total_time
    
        return float(loss), len(self.valloader), metrics  #{"accuracy": float(accuracy)}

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
   

def client_fn(context: Context) -> fl.client.Client:
    """Returns a FlowerClient containing its data partition."""

    partition_id = int(context.node_config["partition-id"])
    partition = fds.load_partition(partition_id, "train")

    # partition into train/validation
    dataset = partition.train_test_split(test_size=0.20, seed=42)
    print(f"Partition: {partition_id} with number of all samples: {len(partition)}, train: {len(dataset['train'])}, test: {len(dataset['test'])}")

    batch_size = 32

    g = torch.Generator()
    g.manual_seed(0)
    trainloader = DataLoader(dataset['train'], batch_size=batch_size, worker_init_fn=seed_worker, generator=g)
    testloader = DataLoader(dataset['test'], batch_size=batch_size, worker_init_fn=seed_worker, generator=g)


    num_samples = len(trainloader.dataset)
    print(f"Number of samples in the trainloader: {num_samples}")
    num_samples = len(testloader.dataset)
    print(f"Number of samples in the testloader: {num_samples}")

    # Let's use the function defined earlier to construct the dataloaders
    # and apply the dataset transformations
    #trainloader, testloader = get_mnist_dataloaders(partition_train_val, batch_size=32)
    context = ts.context_from(client_context)
    file_path = (
            RUN_FOLDER
            / "client_sample"
            / f"client{partition_id}_samples.json"
        )

    save_model_as_json(
        file_path=file_path,
        history={},
        client_id=partition_id,
        extra_results={
            "training examples": len(trainloader.dataset),
            "validation examples": len(testloader.dataset)
        }
    )
    # Let's use the function defined earlier to construct the dataloaders
    # and apply the dataset transformations

    return FlowerClient(trainloader=trainloader, valloader=testloader,context=context,partition_id= partition_id).to_client()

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
import flwr as fl
from typing import List, Tuple, Dict, Optional, Union
from flwr.common import EvaluateRes, FitRes, Scalar
from flwr.server.client_proxy import ClientProxy
from datetime import datetime
from pathlib import Path
import json
import pickle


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


def ndarrays_to_byteparam(ckks_vectors: list[ts.CKKSVector]) -> fl.common.Parameters:
    """
    Convert a list of CKKSVector to serialized Flower Parameters.
    """
    serialized = [vec.serialize() for vec in ckks_vectors]
    return fl.common.ndarrays_to_parameters(serialized)

class BytesStrategy(fl.server.strategy.FedAvg):
    def __init__(self, context: fl.common.Context, run_config: Dict = None, **kwargs):
        set_seed(args.seed)
        super().__init__(**kwargs)
        self.context = context
        self.all_history = []
        # if args.float_16:
        # # timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        #     self.run_folder = Path("/mnt/data-partition/fine_tuning/results_sentiment") / f"run_{coeff_mod_bit_sizes}__float16"
        #     self.run_folder.mkdir(parents=True, exist_ok=True)
        # else:
        # # timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        #     self.run_folder = Path("/mnt/data-partition/fine_tuning/results_sentiment") / f"run_{coeff_mod_bit_sizes}"
        #     self.run_folder.mkdir(parents=True, exist_ok=True)
        self.run_folder = RUN_FOLDER
        self.run_folder.mkdir(parents=True, exist_ok=True)
        self.run_config = run_config or {}
        with open(self.run_folder / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.run_config, f, indent=2)

    def aggregate_fit(self, server_round, results, failures):
        set_seed(args.seed)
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
        traning_time = [fit_res.metrics.get("training time", 0.0) for _, fit_res in results]
        losses = [fit_res.metrics.get("loss on local model", 0.0) for _, fit_res in results]
        accuracies = [fit_res.metrics.get("accuracy on personalized model", 0.0) for _, fit_res in results]
        bandwidth = [fit_res.metrics.get("sent_bytes", 0.0) for _, fit_res in results]
        glo_loss = [fit_res.metrics.get("loss on global model before traning", 0.0) for _, fit_res in results]
        glo_accuracies = [fit_res.metrics.get("accuracy on global model", 0.0) for _, fit_res in results]

        encrypt_time = [fit_res.metrics.get("encryption time", 0.0) for _, fit_res in results]
        decryption_time = [fit_res.metrics.get("decryption time", 0.0) for _, fit_res in results]

        avg_loss = sum(losses) / len(losses) if losses else 0.0
        avg_training = sum(traning_time) / len(traning_time) if losses else 0.0
        encrypt_time_avg = sum(encrypt_time) / len(encrypt_time) if losses else 0.0
        decrypt_time_avg = sum(decryption_time) / len(decryption_time) if losses else 0.0
        avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0
        bandwidth_avg = sum(bandwidth) / len(bandwidth) if losses else 0.0
        g_loss = sum(glo_loss) / len(glo_loss) if losses else 0.0
        g_acc = sum(glo_accuracies) / len(glo_accuracies) if losses else 0.0

        print(f"\u23f1\ufe0f Round {server_round} average personalized loss: {avg_loss:.4f}")
        print(f"\u23f1\ufe0f Round {server_round} average personalized accuracy: {avg_accuracy:.4f}")
        print(f"\u23f1\ufe0f Round {server_round} average fit time: {avg_fit_time:.3f} s")

        new_params = ndarrays_to_byteparam(aggregated_chunks)
        aggregated_model_size = sum(len(param) for param in new_params.tensors)
        round_metrics = {
            "round": server_round,
            "training time": avg_training,
            "fit_total_time": avg_fit_time,
            "loss value on personalized model": avg_loss,
            "encryption avg time":encrypt_time_avg,
            "decryption avg time":decrypt_time_avg,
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
        
    def configure_fit(self, server_round, parameters, client_manager):
        client_instructions = super().configure_fit(server_round, parameters, client_manager)

        updated_instructions = []
        for client_proxy, fit_ins in client_instructions:
            fit_ins.config["server_round"] = server_round
            updated_instructions.append((client_proxy, fit_ins))

        return updated_instructions
    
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
        # timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # if args.float_16:
        #     self.run_folder = Path("/mnt/data-partition/fine_tuning/results_sentiment") / "NO_HE_MODE_FLOAT16"
        #     self.run_folder.mkdir(parents=True, exist_ok=True)
        # else:
        #     self.run_folder = Path("/mnt/data-partition/fine_tuning/results_sentiment") / "NO_HE_MODE_NO_FLOAT16"
        #     self.run_folder.mkdir(parents=True, exist_ok=True)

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
    def configure_fit(self, server_round, parameters, client_manager):
        client_instructions = super().configure_fit(server_round, parameters, client_manager)

        updated_instructions = []
        for client_proxy, fit_ins in client_instructions:
            fit_ins.config["server_round"] = server_round
            updated_instructions.append((client_proxy, fit_ins))

        return updated_instructions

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

set_seed(args.seed)
num_rounds = args.num_rounds
num_clients = 3

def server_fn(context: Context):
    set_seed(args.seed)
    model = Net(vocab_size=vocab_size, embed_dim=20, num_classes=2)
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
            run_config={"coeff_mod_bit_sizes": coeff_mod_bit_sizes,"global_scale" : global_scale, "poly_modulus_degree" : poly_modulus_degree , "use_he" : use_he, "num_rounds": num_rounds , "num_clients": num_clients,"float_16":args.float_16}
        )
    else:
        global_model_init = ndarrays_to_parameters(plain_params)

        strategy = CustomFedAvg(
            fraction_fit=1,
            fraction_evaluate=1,
            initial_parameters=global_model_init,
            evaluate_metrics_aggregation_fn=weighted_average,
            run_config={"use_he": use_he , "num_clients": num_clients, "num_rounds": num_rounds,"float_16":args.float_16}
        )
        

    config = ServerConfig(num_rounds=num_rounds)
    return ServerAppComponents(strategy=strategy, config=config)

# Create your ServerApp
server_app = ServerApp(server_fn=server_fn)

# %%
from flwr.simulation import run_simulation
import ray

# ray.init(num_gpus=1) 

# # run_simulation(
# #     server_app=server_app, client_app=client_app, num_supernodes=num_clients, backend_config={"num_gpus": 1},
# # )
# #  for GPU testing
# run_simulation(
#     server_app=server_app,
#     client_app=client_app,
#     num_supernodes=num_clients,
#     backend_name="ray",
#     backend_config={
#         "init_args": {"num_gpus": 1},
#         "client_resources": {
#             "num_cpus": 1,
#             "num_gpus": 1
#         }
#     },
#     verbose_logging=True
# )


if args.device.lower() == "cpu":
    ray.init()
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=num_clients,
        backend_name="ray",
        backend_config={
            "init_args": {},
            "client_resources": {"num_cpus": 1, "num_gpus": 0}
        },
        verbose_logging=True
    )
else:
    ray.init(num_gpus=1)
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=num_clients,
        backend_name="ray",
        backend_config={
            "init_args": {"num_gpus": 1},
            "client_resources": {"num_cpus": 1, "num_gpus": 1}
        },
        verbose_logging=True
    )








