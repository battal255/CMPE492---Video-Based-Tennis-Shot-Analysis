r"""
train.py - Vurus siniflandirici (CNN-BiLSTM) egitimi + RandomForest baseline.
Kullanim:  python train.py

Girdi : data\processed\sequences.npz   (extract_pose.py ciktisi)
Cikti : weights\shot_classifier.pt
        outputs\reports\metrics.txt
        outputs\reports\confusion_matrix.png
        outputs\reports\training_curve.png

GPU gerekmez: ~200 ornek x 31 kare, CPU'da 1-2 dakikada egitilir.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

DATA = os.path.join("data", "processed", "sequences.npz")
REPORT_DIR = os.path.join("outputs", "reports")
WEIGHTS = os.path.join("weights", "shot_classifier.pt")
EPOCHS, BATCH, LR, PATIENCE = 200, 32, 1e-3, 30
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


class CNNBiLSTM(nn.Module):
    """1D-CNN ile yerel hareket ozellikleri + BiLSTM ile zaman dizisi."""

    def __init__(self, n_feat, n_cls, hid=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_feat, hid, 5, padding=2), nn.BatchNorm1d(hid), nn.ReLU(),
            nn.Conv1d(hid, hid, 5, padding=2), nn.BatchNorm1d(hid), nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.lstm = nn.LSTM(hid, hid, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(4 * hid, 64), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(64, n_cls))

    def forward(self, x):                       # x: (B, T, F)
        z = self.cnn(x.transpose(1, 2)).transpose(1, 2)   # (B, T, hid)
        z, _ = self.lstm(z)                               # (B, T, 2*hid)
        z = torch.cat([z.mean(1), z.max(1).values], dim=1)
        return self.head(z)


def augment(xb):
    """Kucuk gurultu + rastgele zaman kaydirma (+-3 kare)."""
    xb = xb + 0.05 * torch.randn_like(xb)
    shift = np.random.randint(-3, 4)
    if shift:
        xb = torch.roll(xb, shift, dims=1)
        if shift > 0:
            xb[:, :shift] = xb[:, shift:shift + 1]
        else:
            xb[:, shift:] = xb[:, shift - 1:shift]
    return xb


def main():
    d = np.load(DATA, allow_pickle=True)
    X, y, labels = d["X"].astype(np.float32), d["y"], list(d["labels"])
    present = sorted(set(y.tolist()))
    labels = [str(labels[i]) for i in present]               # sadece verisi olan siniflar
    remap = {old: new for new, old in enumerate(present)}
    y = np.array([remap[v] for v in y])
    n_cls = len(labels)
    print(f"X {X.shape}, siniflar: {dict(zip(labels, np.bincount(y)))}")

    # %70 train / %15 val / %15 test (sinif oranlari korunarak)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y,
                                                random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5,
                                              stratify=y_tmp, random_state=SEED)

    mean = X_tr.reshape(-1, X.shape[2]).mean(0)
    std = X_tr.reshape(-1, X.shape[2]).std(0) + 1e-6
    norm = lambda a: (a - mean) / std

    # ---- Baseline: RandomForest (duzlestirilmis ozellikler) ----
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED)
    rf.fit(norm(X_tr).reshape(len(X_tr), -1), y_tr)
    rf_acc = accuracy_score(y_te, rf.predict(norm(X_te).reshape(len(X_te), -1)))
    print(f"RandomForest baseline test acc: {rf_acc:.3f}")

    # ---- CNN-BiLSTM ----
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = lambda a: torch.tensor(norm(a), dtype=torch.float32)
    Xtr_t, Xva_t, Xte_t = t(X_tr), t(X_va), t(X_te)
    ytr_t = torch.tensor(y_tr)
    model = CNNBiLSTM(X.shape[2], n_cls).to(dev)
    w = torch.tensor(len(y_tr) / (n_cls * np.bincount(y_tr, minlength=n_cls)),
                     dtype=torch.float32).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    hist = {"train_loss": [], "val_acc": []}
    best_acc, best_state, wait = -1, None, 0
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        ep_loss = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            xb = augment(Xtr_t[idx].clone()).to(dev)
            loss = loss_fn(model(xb), ytr_t[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            va_acc = (model(Xva_t.to(dev)).argmax(1).cpu().numpy() == y_va).mean()
        hist["train_loss"].append(ep_loss / len(Xtr_t))
        hist["val_acc"].append(va_acc)
        if va_acc > best_acc:
            best_acc, wait = va_acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if ep % 10 == 0:
            print(f"epoch {ep:3d}  loss {hist['train_loss'][-1]:.3f}  val_acc {va_acc:.3f}")
        if wait >= PATIENCE:
            print(f"Erken durdurma: epoch {ep}")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xte_t.to(dev)).argmax(1).cpu().numpy()
    acc = accuracy_score(y_te, pred)
    report = classification_report(y_te, pred, target_names=labels, digits=3, zero_division=0)
    cm = confusion_matrix(y_te, pred, labels=list(range(n_cls)))

    # ---- Kaydet ----
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": torch.tensor(mean), "std": torch.tensor(std),
                "labels": labels, "n_feat": X.shape[2], "T": X.shape[1]}, WEIGHTS)

    summary = (f"Ornek sayisi: train {len(y_tr)}, val {len(y_va)}, test {len(y_te)}\n"
               f"RandomForest baseline test accuracy: {rf_acc:.3f}\n"
               f"CNN-BiLSTM test accuracy: {acc:.3f}  (en iyi val acc {best_acc:.3f})\n\n"
               f"{report}\nConfusion matrix (satir=gercek, sutun=tahmin):\n"
               f"{labels}\n{cm}\n")
    with open(os.path.join(REPORT_DIR, "metrics.txt"), "w") as fh:
        fh.write(summary)
    print("\n" + summary)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_cls), labels, rotation=30)
    ax.set_yticks(range(n_cls), labels)
    for i in range(n_cls):
        for j in range(n_cls):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"CNN-BiLSTM test acc = {acc:.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "confusion_matrix.png"), dpi=150)

    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.plot(hist["train_loss"], label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax2 = ax1.twinx()
    ax2.plot(hist["val_acc"], color="tab:orange", label="val acc")
    ax2.set_ylabel("val accuracy")
    fig.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "training_curve.png"), dpi=150)
    print(f"Model -> {WEIGHTS}\nGrafikler -> {REPORT_DIR}")


if __name__ == "__main__":
    main()
