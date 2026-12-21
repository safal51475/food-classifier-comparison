import torch, torch.nn as nn, time
from torchvision import datasets, transforms, models
from torch.utils.data import Dataset, DataLoader

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Normalize(mean, std)])
val_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(mean, std)])

CLASSES = ["pizza", "sushi", "ramen", "samosa", "hamburger",
           "french_fries", "ice_cream", "pancakes", "tacos", "donuts"]

class FoodSubset(Dataset):
    def __init__(self, split, tf):
        self.base = datasets.Food101("data", split=split, download=True, transform=tf)
        ids = [self.base.class_to_idx[c] for c in CLASSES]
        self.map = {c: i for i, c in enumerate(ids)}
        self.idx = [i for i, l in enumerate(self.base._labels) if l in self.map]
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        x, y = self.base[self.idx[i]]
        return x, self.map[y]

train_ds = FoodSubset("train", train_tf)
val_ds = FoodSubset("test", val_tf)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=32, num_workers=0)

print("Train images:", len(train_ds), "| Val images:", len(val_ds))

def get_model(name, n=len(CLASSES)):
    if name == "resnet18":
        m = models.resnet18(weights="DEFAULT")
        for p in m.parameters(): p.requires_grad = False
        m.fc = nn.Linear(m.fc.in_features, n)
    elif name == "mobilenet_v3":
        m = models.mobilenet_v3_small(weights="DEFAULT")
        for p in m.parameters(): p.requires_grad = False
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights="DEFAULT")
        for p in m.parameters(): p.requires_grad = False
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    return m.to(device)

def sync():
    if device == "mps": torch.mps.synchronize()
    elif device == "cuda": torch.cuda.synchronize()

def train_and_eval(name, epochs=3):
    print(f"\nTraining {name}...")
    model = get_model(name)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss_fn(model(x), y).backward(); opt.step()
        print(f"  epoch {ep+1}/{epochs} done")

    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item(); total += len(y)

    dummy = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        for _ in range(10): model(dummy)
        sync(); t = time.time()
        for _ in range(100): model(dummy)
        sync()
    ms = (time.time() - t) / 100 * 1000

    size_mb = sum(p.numel() for p in model.parameters()) * 4 / 1e6
    torch.save(model.state_dict(), f"{name}.pth")
    return dict(model=name, acc=round(correct / total * 100, 1),
                size_mb=round(size_mb, 1), ms_per_image=round(ms, 1))

if __name__ == "__main__":
    import pandas as pd
    results = [train_and_eval(n) for n in ["resnet18", "mobilenet_v3", "efficientnet_b0"]]
    df = pd.DataFrame(results)
    print(df)
    df.to_csv("results.csv", index=False)