# cifar10_one_optimizer_efficientnet.py
# Run one optimizer at a time:
# python cifar10_one_optimizer_efficientnet.py --opt SGD

import os
import argparse
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split, Subset

# ------------------------------
# CONFIGURATION / HYPERPARAMETERS
# ------------------------------
RANDOM_SEED = 42
BATCH_SIZE = 64            # lower to reduce OOM risk
EPOCHS = 100
LR = 1e-3
L2_WEIGHT_DECAY = 1e-4
L1_LAMBDA = 1e-5
DROPOUT_PROB = 0.5
NUM_WORKERS = 4

BASE_RESULTS_DIR = "results_cifar10_oneopt_efficientnet"
SPLITS_FILE = "splits.npz"   # saved once and reused to ensure identical splits

# Optionally force a specific GPU (uncomment and set index if needed)
# os.environ["CUDA_VISIBLE_DEVICES"] = "2"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ------------------------------
# MODEL (EfficientNet instead of CNN/ResNet)
# ------------------------------
class EfficientNetB0CIFAR(nn.Module):
    """
    EfficientNet-B0 adapted for CIFAR-10:
    - Uses torchvision.models.efficientnet_b0 (no pretrained weights)
    - Final classifier changed to output 10 classes
    - Optional configurable dropout before final FC
    """
    def __init__(self, dropout_prob=0.0):
        super(EfficientNetB0CIFAR, self).__init__()
        # weights=None → no pretrained weights, avoids download
        self.backbone = torchvision.models.efficientnet_b0(weights=None)

        # Replace classifier with our own (Dropout + Linear to 10 classes)
        in_features = self.backbone.classifier[1].in_features
        if dropout_prob > 0:
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=dropout_prob, inplace=True),
                nn.Linear(in_features, 10)
            )
        else:
            # keep structure but change the final Linear only
            self.backbone.classifier[1] = nn.Linear(in_features, 10)

    def forward(self, x):
        return self.backbone(x)

# ------------------------------
# DATA PREPARATION (with persistent splits)
# ------------------------------
def create_or_load_splits(dataset_root="./data"):
    """
    Creates and saves split indices the first time; loads them subsequently.
    Splits the CIFAR-10 train set (50k) into:
      - 80% train_val (40k) and 20% test (10k)
      - from 40k -> 75% train (30k) and 25% val (10k)
    Returns: train_indices, val_indices, test_indices
    """
    if os.path.exists(SPLITS_FILE):
        data = np.load(SPLITS_FILE)
        train_idx = data["train_idx"].tolist()
        val_idx = data["val_idx"].tolist()
        test_idx = data["test_idx"].tolist()
        print(f"Loaded existing splits from {SPLITS_FILE}.")
        return train_idx, val_idx, test_idx

    print("Creating new splits and saving to", SPLITS_FILE)
    # we need the dataset only to know length and to ensure deterministic splits
    transform_dummy = transforms.Compose([transforms.ToTensor()])
    full = torchvision.datasets.CIFAR10(root=dataset_root, train=True, download=True, transform=transform_dummy)
    total = len(full)  # 50k
    train_val_size = int(0.8 * total)      # 40k
    test_size = total - train_val_size     # 10k

    g = torch.Generator().manual_seed(RANDOM_SEED)
    # first split into train_val and test
    train_val_subset, test_subset = random_split(full, [train_val_size, test_size], generator=g)

    # then split train_val into train and val
    train_size = int(0.75 * train_val_size)  # 30k
    val_size = train_val_size - train_size   # 10k
    g2 = torch.Generator().manual_seed(RANDOM_SEED + 1)
    train_subset, val_subset = random_split(train_val_subset, [train_size, val_size], generator=g2)

    train_idx = train_subset.indices
    val_idx = val_subset.indices
    test_idx = test_subset.indices

    np.savez_compressed(SPLITS_FILE, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
    print(f"Saved splits to {SPLITS_FILE}")
    return train_idx, val_idx, test_idx

def prepare_loaders(train_idx, val_idx, test_idx):
    # transforms
    # Note: EfficientNet is usually used with 224x224 inputs and normalization,
    # but here we keep your original 32x32 pipeline for minimal change.
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
    ])
    transform_eval = transforms.Compose([
        transforms.ToTensor(),
    ])

    # create base datasets with appropriate transforms
    dataset_aug = torchvision.datasets.CIFAR10(root="./data", train=True, download=False, transform=transform_train)
    dataset_clean = torchvision.datasets.CIFAR10(root="./data", train=True, download=False, transform=transform_eval)

    train_dataset = Subset(dataset_aug, train_idx)
    val_dataset = Subset(dataset_clean, val_idx)
    test_dataset = Subset(dataset_clean, test_idx)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)
    return train_loader, val_loader, test_loader

# ------------------------------
# L1 regularization
# ------------------------------
def l1_regularization(model):
    l1 = 0.0
    for p in model.parameters():
        l1 = l1 + torch.sum(torch.abs(p))
    return L1_LAMBDA * l1

# ------------------------------
# train / eval helpers (memory careful)
# ------------------------------
def train_one_epoch_minibatch(model, optimizer, criterion, loader):
    model.train()
    running = 0.0
    total = 0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y) + l1_regularization(model)
        loss.backward()
        optimizer.step()

        running += loss.item() * x.size(0)
        total += x.size(0)

        # free
        del outputs, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return running / total

@torch.no_grad()
def evaluate(model, criterion, loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        outputs = model(x)
        loss = criterion(outputs, y)

        outputs_cpu = outputs.detach().cpu()
        y_cpu = y.detach().cpu()

        total_loss += loss.item() * x.size(0)
        _, preds = outputs_cpu.max(1)
        correct += preds.eq(y_cpu).sum().item()
        total += x.size(0)

        del outputs, outputs_cpu, y_cpu, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    avg_loss = total_loss / total
    acc = 100.0 * correct / total
    return avg_loss, acc

# ------------------------------
# optimizers factory
# ------------------------------
def make_optimizer(name, model):
    name = name.lower()
    if name == "gd":
        return optim.SGD(model.parameters(), lr=LR, momentum=0.0, weight_decay=L2_WEIGHT_DECAY)
    if name == "sgd":
        return optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=L2_WEIGHT_DECAY)
    if name == "adam":
        return optim.Adam(model.parameters(), lr=LR, weight_decay=L2_WEIGHT_DECAY)
    if name == "rmsprop":
        return optim.RMSprop(model.parameters(), lr=LR, weight_decay=L2_WEIGHT_DECAY)
    if name == "adagrad":
        return optim.Adagrad(model.parameters(), lr=LR, weight_decay=L2_WEIGHT_DECAY)
    if name == "adadelta":
        return optim.Adadelta(model.parameters(), lr=LR, weight_decay=L2_WEIGHT_DECAY)
    if name == "nadam":
        return optim.NAdam(model.parameters(), lr=LR, weight_decay=L2_WEIGHT_DECAY)
    if name == "adamax":
        return optim.Adamax(model.parameters(), lr=LR, weight_decay=L2_WEIGHT_DECAY)
    if name == "amsgrad":
        return optim.Adam(model.parameters(), lr=LR, weight_decay=L2_WEIGHT_DECAY, amsgrad=True)
    raise ValueError(f"Unknown optimizer: {name}")

# ------------------------------
# main runner
# ------------------------------
def run_one_optimizer(opt_name):
    # prepare splits and loaders (same for all runs)
    train_idx, val_idx, test_idx = create_or_load_splits()
    train_loader, val_loader, test_loader = prepare_loaders(train_idx, val_idx, test_idx)

    # results folder for this optimizer
    opt_results_dir = os.path.join(BASE_RESULTS_DIR, opt_name)
    os.makedirs(opt_results_dir, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"Running optimizer: {opt_name}, epochs: {EPOCHS}, batch_size: {BATCH_SIZE}")
    print(f"Results saved to: {opt_results_dir}")

    criterion = nn.CrossEntropyLoss()

    # Use EfficientNetB0CIFAR instead of SimpleCNN/ResNet
    model = EfficientNetB0CIFAR(dropout_prob=DROPOUT_PROB).to(DEVICE)
    optimizer = make_optimizer(opt_name, model)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "test_loss": [],
               "train_acc": [], "val_acc": [], "test_acc": []}

    start_time = time.time()
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch_minibatch(model, optimizer, criterion, train_loader)

        val_loss, val_acc = evaluate(model, criterion, val_loader)
        test_loss, test_acc = evaluate(model, criterion, test_loader)
        train_eval_loss, train_eval_acc = evaluate(model, criterion, train_loader)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_eval_loss)
        history["val_loss"].append(val_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_eval_acc)
        history["val_acc"].append(val_acc)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch:02d} | Train={train_eval_loss:.4f}/{train_eval_acc:.2f}% | "
              f"Val={val_loss:.4f}/{val_acc:.2f}% | Test={test_loss:.4f}/{test_acc:.2f}%")

    duration = time.time() - start_time

    # save per-epoch CSV and summary
    df = pd.DataFrame(history)
    df.to_csv(os.path.join(opt_results_dir, f"{opt_name}_per_epoch.csv"), index=False)

    final = {
        "optimizer": opt_name,
        "train_loss": history["train_loss"][-1],
        "val_loss": history["val_loss"][-1],
        "test_loss": history["test_loss"][-1],
        "train_acc": history["train_acc"][-1],
        "val_acc": history["val_acc"][-1],
        "test_acc": history["test_acc"][-1],
        "time_sec": duration
    }
    pd.DataFrame([final]).to_csv(os.path.join(opt_results_dir, f"{opt_name}_summary.csv"), index=False)
    print("Saved results for", opt_name)

    # cleanup GPU memory
    del model
    del optimizer
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

# ------------------------------
# CLI
# ------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", type=str, required=True,
                        help="Optimizer name: GD, SGD, Adam, RMSprop, Adagrad, Adadelta, NAdam, AdaMax, AMSGrad")
    args = parser.parse_args()
    opt_name = args.opt

    valid = {"GD","SGD","Adam","RMSprop","Adagrad","Adadelta","NAdam","AdaMax","AMSGrad"}
    if opt_name not in valid:
        raise ValueError(f"Unknown optimizer {opt_name}. Valid: {sorted(valid)}")

    os.makedirs(BASE_RESULTS_DIR, exist_ok=True)
    run_one_optimizer(opt_name)
