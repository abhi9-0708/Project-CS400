import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np

# -----------------------------------------
# 1. DEVICE
# -----------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# -----------------------------------------
# 2. DATASET + TRANSFORMS
# -----------------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010))
])

dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

# 80% of train → train+val
train_total = int(0.8 * len(dataset))
val_len = len(dataset) - train_total

train_ds, val_ds = random_split(dataset, [train_total, val_len])

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)

# -----------------------------------------
# 3. SIMPLE DENSE BLOCK (for demonstration)
# -----------------------------------------
class SmallDenseBlock(nn.Module):
    def __init__(self, in_channels, growth_rate=32):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            nn.Conv2d(in_channels, growth_rate, kernel_size=3, padding=1)
        )
        self.layer2 = nn.Sequential(
            nn.BatchNorm2d(in_channels + growth_rate),
            nn.ReLU(),
            nn.Conv2d(in_channels + growth_rate, growth_rate, kernel_size=3, padding=1)
        )

    def forward(self, x):
        x1 = self.layer1(x)
        x2 = self.layer2(torch.cat([x, x1], dim=1))
        return torch.cat([x, x1, x2], dim=1)

# -----------------------------------------
# 4. MODEL (with optional dropout)
# -----------------------------------------
class CIFARModel(nn.Module):
    def __init__(self, use_dropout=False):
        super().__init__()
        self.use_dropout = use_dropout

        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)

        self.block = SmallDenseBlock(64, growth_rate=32)
        out_channels = 64 + 32 + 32   # dense output = 128

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(out_channels, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.block(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)

        if self.use_dropout:
            x = self.dropout(x)

        return self.fc(x)

# -----------------------------------------
# 5. TRAIN + EVAL FUNCTIONS
# -----------------------------------------
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item()

            _, pred = out.max(1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)

    avg_loss = total_loss / len(loader)
    acc = correct / total
    return avg_loss, acc

def train_model(use_dropout=False, use_l2=False, epochs=20):
    print("\n====================================")
    print("Training model:")
    print("Dropout =", use_dropout, " | L2 Regularization =", use_l2)
    print("====================================\n")

    model = CIFARModel(use_dropout=use_dropout).to(device)

    # L2 = weight_decay
    weight_decay = 5e-4 if use_l2 else 0.0

    optimizer = optim.SGD(model.parameters(),
                          lr=0.01,
                          momentum=0.9,
                          weight_decay=weight_decay)

    criterion = nn.CrossEntropyLoss()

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

        # Validation after each epoch
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        print(f"Epoch {epoch}/{epochs}")
        print(f"Training Loss      : {running_loss/len(train_loader):.4f}")
        print(f"Validation Loss    : {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc*100:.2f}%")
        print("----------------------------------")

    return model

# -----------------------------------------
# 6. TRAINING EXPERIMENTS
# -----------------------------------------

# A) No Regularization
model_no_reg = train_model(use_dropout=False, use_l2=False)

# B) Only L2 Regularization
model_l2 = train_model(use_dropout=False, use_l2=True)

# C) Only Dropout
model_dropout = train_model(use_dropout=True, use_l2=False)

# D) Dropout + L2
model_both = train_model(use_dropout=True, use_l2=True)

