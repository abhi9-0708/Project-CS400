import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os

# =========================================================
# 1. DEVICE
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# =========================================================
# 2. TRANSFORMS & DATASET
# =========================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])

train_full = datasets.CIFAR10("./data", train=True, download=True, transform=transform)
test_ds     = datasets.CIFAR10("./data", train=False, download=True, transform=transform)

train_len = int(0.8 * len(train_full))
val_len   = len(train_full) - train_len

train_ds, val_ds = random_split(train_full, [train_len, val_len])

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False)
test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False)

# =========================================================
# 3. DENSE BLOCK MODEL
# =========================================================
class DenseLayer(nn.Module):
    def __init__(self, in_c, growth):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_c),
            nn.ReLU(),
            nn.Conv2d(in_c, growth, kernel_size=3, padding=1, bias=False)
        )

    def forward(self, x):
        out = self.net(x)
        return torch.cat([x, out], dim=1)

class SmallDense(nn.Module):
    def __init__(self, use_dropout=False):
        super().__init__()
        self.use_dropout = use_dropout

        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.l1 = DenseLayer(64, 32)
        self.l2 = DenseLayer(96, 32)

        self.bn = nn.BatchNorm2d(128)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.l1(x)
        x = self.l2(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)

        if self.use_dropout:
            x = self.dropout(x)

        return self.fc(x)

# =========================================================
# 4. AdaBelief Optimizer
# =========================================================
class AdaBelief(optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9,0.999), eps=1e-8, weight_decay=0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super(AdaBelief, self).__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            wd = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad.data

                if wd != 0:
                    g = g.add(p.data, alpha=wd)

                state = self.state[p]
                if len(state) == 0:
                    state['m'] = torch.zeros_like(p.data)
                    state['s'] = torch.zeros_like(p.data)

                m, s = state['m'], state['s']

                m.mul_(beta1).add_(g, alpha=1 - beta1)
                s.mul_(beta2).addcmul_(g - m, g - m, value=1 - beta2)

                m_hat = m / (1 - beta1)
                s_hat = s / (1 - beta2)

                p.data.addcdiv_(m_hat, (s_hat.sqrt() + eps), value=-lr)

# =========================================================
# 5. Weight Decay Separation
# =========================================================
def separate_weight_decay(model, wd_conv=5e-4, wd_fc=1e-3):
    conv_params, fc_params = [], []
    for name, param in model.named_parameters():
        if "fc" in name:
            fc_params.append(param)
        else:
            conv_params.append(param)

    return [
        {"params": conv_params, "weight_decay": wd_conv},
        {"params": fc_params,  "weight_decay": wd_fc},
    ]

# =========================================================
# 6. Evaluation Function
# =========================================================
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total, correct = 0, 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item()

            _, pred = out.max(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)

    return total_loss / len(loader), (correct / total) * 100

# =========================================================
# 7. Confusion Matrix
# =========================================================
def generate_confusion_matrix(model, loader):
    model.eval()
    preds, targets = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            _, p = out.max(1)
            preds.extend(p.cpu().numpy())
            targets.extend(y.numpy())

    cm = confusion_matrix(targets, preds)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

# =========================================================
# 8. Training Function
# =========================================================
def train_one_run(optimizer_name, scheduler_name, use_dropout, use_l2, epochs=50):
    print(f"\nRunning: {optimizer_name} | {scheduler_name} | Dropout={use_dropout} | L2={use_l2}")

    model = SmallDense(use_dropout).to(device)
    criterion = nn.CrossEntropyLoss()

    # ---------------- OPTIMIZER ----------------
    if optimizer_name == "SGD":
        params = separate_weight_decay(model) if use_l2 else model.parameters()
        optimizer = optim.SGD(params, lr=0.01, momentum=0.9)

    elif optimizer_name == "Adam":
        optimizer = optim.Adam(
            model.parameters(), lr=0.001,
            weight_decay=5e-4 if use_l2 else 0
        )

    elif optimizer_name == "RMSprop":
        optimizer = optim.RMSprop(model.parameters(), lr=0.001, momentum=0.9)

    elif optimizer_name == "AdaBelief":
        optimizer = AdaBelief(
            model.parameters(), lr=0.001,
            weight_decay=5e-4 if use_l2 else 0
        )

    # ---------------- LR SCHEDULER ----------------
    if scheduler_name == "StepLR":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    elif scheduler_name == "Cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    elif scheduler_name == "Plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

    train_losses, val_losses, val_accs = [], [], []

    # ---------------- TRAIN LOOP ----------------
    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        if scheduler_name == "Plateau":
            scheduler.step(val_loss)
        else:
            scheduler.step()

        print(f"Epoch {epoch}/{epochs} | Train={train_loss:.4f} | Val={val_loss:.4f} | Acc={val_acc:.2f}%")

    print("Generating confusion matrix for this run...")
    generate_confusion_matrix(model, val_loader)

    return train_losses, val_losses, val_accs

# =========================================================
# 9. Experiments
# =========================================================
experiments = [
    ("SGD", "StepLR", False, False),
    ("SGD", "Cosine", True, True),
    ("Adam", "Cosine", False, True),
    ("RMSprop", "StepLR", True, False),
    ("AdaBelief", "Plateau", True, True),
]

results = {}

for exp in experiments:
    opti, sched, drp, l2 = exp
    tl, vl, va = train_one_run(opti, sched, drp, l2)
    results[exp] = (tl, vl, va)

# =========================================================
# 10. Plot All Curves
# =========================================================
for exp, metrics in results.items():
    tl, vl, va = metrics

    plt.figure(figsize=(7,5))
    plt.plot(tl, label="Train Loss")
    plt.plot(vl, label="Validation Loss")
    plt.title(f"Loss Curves {exp}")
    plt.legend()
    plt.show()

    plt.figure(figsize=(7,5))
    plt.plot(va, label="Validation Accuracy")
    plt.title(f"Accuracy Curve {exp}")
    plt.legend()
    plt.show()

# =========================================================
# 11. Comparison Table
# =========================================================
rows = []
for key, value in results.items():
    opti, sched, drp, l2 = key
    tl, vl, va = value
    rows.append([
        opti, sched, drp, l2,
        min(vl), max(va)
    ])

df = pd.DataFrame(rows, columns=[
    "Optimizer", "Scheduler", "Dropout", "L2",
    "Best Val Loss", "Best Val Accuracy"
])

print("\n=== FINAL COMPARISON TABLE ===")
print(df)

