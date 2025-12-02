# ==============================================================
# Tiny-ImageNet Training for 4 Architectures × Multiple Optimizers
# Models: TinyNet (CNN), GoogleNet, ResNet18, EfficientNet-B0
# Run ALL automatically — no CLI needed
# ==============================================================

import os, time, torch, random
import numpy as np, pandas as pd
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import googlenet, resnet18, efficientnet_b0

# =========================== CONFIG ============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH = "./tiny-imagenet-200"
RESULTS_DIR = "RESULTS_4_MODELS"
SPLITS_FILE="tiny_splits.npz"

EPOCHS = 120          # reduce for multi-run
BATCH_SIZE = 100
LR  = 1e-3
L2_WD = 1e-4
L1_LAMBDA = 1e-6
NUM_WORKERS = 4
random.seed(42); np.random.seed(42); torch.manual_seed(42)

# =========================== MODEL 1: CNN =======================
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.3),
            nn.Conv2d(128,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.4),
            nn.Conv2d(256,512,3,padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.4)
        )
        self.fc = nn.Sequential(nn.Linear(512*8*8,1024), nn.ReLU(), nn.Dropout(0.5),
                                nn.Linear(1024,200))  # 200 classes

    def forward(self,x):
        x=self.features(x)
        x=x.view(x.size(0),-1)
        return self.fc(x)

# ======================= MODEL FACTORY ==========================
def get_model(name):
    if name=="CNN": 
        return TinyNet().to(DEVICE)

    if name=="GoogleNet":
        m = googlenet(weights=None)                 # no pretrained required
        m.fc = nn.Linear(m.fc.in_features,200)
        return m.to(DEVICE)

    if name=="ResNet":
        m = resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features,200)
        return m.to(DEVICE)

    if name=="EfficientNet":
        m = efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features,200)
        return m.to(DEVICE)

    raise ValueError("Invalid model name")

# ========================= DATA LOADING ==========================
def load_data():
    if os.path.exists(SPLITS_FILE):
        d=np.load(SPLITS_FILE)
        return d["train"],d["val"],d["test"]

    base=ImageFolder(f"{DATA_PATH}/train", transform=transforms.ToTensor())
    total=len(base); train=int(0.70*total); val=int(0.15*total); test=total-train-val

    g=torch.Generator().manual_seed(42)
    tr,mid=random_split(base,[train,val+test],generator=g)
    g2=torch.Generator().manual_seed(43)
    va,te=random_split(mid,[val,test],generator=g2)

    np.savez_compressed(SPLITS_FILE,train=tr.indices,val=va.indices,test=te.indices)
    return tr.indices,va.indices,te.indices

def create_loaders(t,v,s):
    aug=transforms.Compose([transforms.Resize((64,64)),
                            transforms.RandomHorizontalFlip(),
                            transforms.RandomCrop(64,padding=4),
                            transforms.ToTensor()])
    clean=transforms.Compose([transforms.Resize((64,64)),transforms.ToTensor()])

    train=ImageFolder(f"{DATA_PATH}/train",transform=aug)
    valid=ImageFolder(f"{DATA_PATH}/train",transform=clean)

    tset=Subset(train,t); vset=Subset(valid,v); test=Subset(valid,s)

    return DataLoader(tset,BATCH_SIZE,True,num_workers=4),\
           DataLoader(vset,BATCH_SIZE,False),\
           DataLoader(test,BATCH_SIZE,False)

# ====================== TRAIN FUNCTIONS ==========================
def train_one(model,opt,crit,loader):
    model.train(); total=0; loss_sum=0
    for x,y in loader:
        x,y=x.to(DEVICE),y.to(DEVICE)
        opt.zero_grad()
        out=model(x)
        loss=crit(out,y)+L1_LAMBDA*sum(p.abs().sum() for p in model.parameters())
        loss.backward(); opt.step()
        loss_sum+=loss.item()*x.size(0); total+=x.size(0)
    return loss_sum/total

@torch.no_grad()
def evaluate(model,crit,loader):
    model.eval(); total=0;correct=0;loss_sum=0
    for x,y in loader:
        x,y=x.to(DEVICE),y.to(DEVICE)
        out=model(x); loss=crit(out,y)
        _,p=out.max(1)
        correct+=p.eq(y).sum().item(); total+=y.size(0)
        loss_sum+=loss.item()*y.size(0)
    return loss_sum/total,100*correct/total

# =================== RUN — 4 MODELS × ALL OPTIMIZERS ==============
OPTIMIZERS=["SGD","Adam","RMSprop","Adagrad","Adadelta","NAdam","AdaMax","AMSGrad"]

def make_optimizer(name,model):
    name=name.lower()
    if name=="sgd": return optim.SGD(model.parameters(),lr=LR,momentum=0.9,weight_decay=L2_WD)
    if name=="adam": return optim.Adam(model.parameters(),lr=LR,weight_decay=L2_WD)
    if name=="rmsprop": return optim.RMSprop(model.parameters(),lr=LR)
    if name=="adagrad": return optim.Adagrad(model.parameters(),lr=LR)
    if name=="adadelta": return optim.Adadelta(model.parameters(),lr=LR)
    if name=="nadam": return optim.NAdam(model.parameters(),lr=LR)
    if name=="adamax": return optim.Adamax(model.parameters(),lr=LR)
    if name=="amsgrad": return optim.Adam(model.parameters(),lr=LR,amsgrad=True)
    raise ValueError

# ================== MAIN LOOP ====================================
train_idx,val_idx,test_idx=load_data()
train_l,val_l,test_l=create_loaders(train_idx,val_idx,test_idx)
models=["CNN","GoogleNet","ResNet","EfficientNet"]

for model_name in models:
    for opt_name in OPTIMIZERS:

        print(f"\n🔥 Training {model_name} using {opt_name} ...")
        model=get_model(model_name)
        optimizer=make_optimizer(opt_name,model)
        criterion=nn.CrossEntropyLoss()

        history={"epoch":[],"train_acc":[],"val_acc":[],"test_acc":[]}

        for epoch in range(1,EPOCHS+1):
            train_loss=train_one(model,optimizer,criterion,train_l)
            trL,trA=evaluate(model,criterion,train_l)
            vL,vA=evaluate(model,criterion,val_l)
            tL,tA=evaluate(model,criterion,test_l)

            print(f"[{model_name}-{opt_name}] Epoch {epoch:02d} | Train={trA:.1f}% Val={vA:.1f}% Test={tA:.1f}%")

            history["epoch"].append(epoch)
            history["train_acc"].append(trA)
            history["val_acc"].append(vA)
            history["test_acc"].append(tA)

        # save result CSV
        save_path=f"{RESULTS_DIR}/{model_name}_{opt_name}.csv"
        os.makedirs(RESULTS_DIR,exist_ok=True)
        pd.DataFrame(history).to_csv(save_path,index=False)
        print(f"✔ Result saved: {save_path}")

