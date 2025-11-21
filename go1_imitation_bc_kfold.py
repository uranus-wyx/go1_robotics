#!/usr/bin/env python3
"""
Unitree Go1 Imitation Learning (Images -> Twist)
-------------------------------------------------
Tasks covered:
1) Extract inputs/outputs to NumPy arrays / PyTorch tensors (image -> Twist=[vx, vy, wz]).
2) Train a neural network to predict Twist given an image.
   - Train/test split
   - K-fold cross validation (KFold)

Two data ingestion modes are provided:
(A) Folder+CSV mode (default):
    - images_dir/: PNG/JPG frames (e.g., 000001.png)
    - labels.csv: columns [fname, vx, vy, wz]
(B) ROS bag mode (optional):
    - Reads sensor_msgs/Image and geometry_msgs/Twist from a bag, aligns by timestamp.
      (Requires: rosbag, cv2, cv_bridge; tested in ROS Noetic environments.)

Minimal usage (folder+CSV):
$ python go1_imitation_bc_kfold.py \
    --images_dir /path/to/images \
    --labels_csv /path/to/labels.csv \
    --out_dir ./runs \
    --epochs 10 --batch_size 64 --kfold 5

Author: ChatGPT (Yuni helper)
"""

import argparse
import os
import json
from pathlib import Path
import random
import math

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn

from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, r2_score

import matplotlib
matplotlib.use("Agg")  # 無螢幕環境也能存檔
import matplotlib.pyplot as plt

# ------------------------------
# Utilities
# ------------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str | Path):
    Path(p).mkdir(parents=True, exist_ok=True)

def plot_series(y_values, title, y_label, out_png):
    """單折線圖：x 為 epoch (1..N)，y 為指標值"""
    xs = list(range(1, len(y_values)+1))
    plt.figure()
    plt.plot(xs, y_values)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(y_label)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()

def save_history_csv(history, out_csv):
    """
    history: dict with lists, e.g. {
      'epoch': [...], 'train_loss': [...], 'val_mae': [...], 'val_r2': [...]
    }
    """
    import csv
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        keys = ["epoch","train_loss","val_mae","val_r2"]
        w.writerow(keys)
        for i in range(len(history["epoch"])):
            w.writerow([history[k][i] for k in keys])

# ------------------------------
# (A) Folder + CSV extractor
# ------------------------------

def load_folder_csv(labels_csv: str | Path, images_dir: str | Path):
    """Load a labels.csv with columns [fname, vx, vy, wz].
    Returns:
        df: pandas DataFrame
        abs_paths: list of absolute image paths aligned to df rows
    """
    df = pd.read_csv(labels_csv)
    required = {"fname", "vx", "vy", "wz"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"labels.csv missing columns: {missing}")

    # Ensure numeric dtypes (avoid numpy.object_ from CSV)
    for col in ["vx", "vy", "wz"]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    # Optional: if any NaN remain, you can drop or fill. Here we fill with 0 for robustness.
    df[["vx", "vy", "wz"]] = df[["vx", "vy", "wz"]].fillna(0.0)

    images_dir = Path(images_dir)
    abs_paths = [str(images_dir / f) for f in df["fname"].tolist()]

    # Basic check
    for p in abs_paths[:5]:
        if not Path(p).exists():
            raise FileNotFoundError(f"Image not found: {p}")

    return df, abs_paths


# ------------------------------
# (B) ROS bag extractor (optional)
# ------------------------------
# This section is only executed if user passes --rosbag. Safe to run without ROS.

def rosbag_extract_to_csv(rosbag_path: str, image_topic: str, twist_topic: str, out_images_dir: str, out_csv: str,
                          image_scale: int = 1):
    """Extract images and twist from a ROS bag and save folder+CSV.
    Requirements: rosbag, cv_bridge, OpenCV.
    """
    import rosbag  # type: ignore
    import cv2     # type: ignore
    from cv_bridge import CvBridge  # type: ignore

    ensure_dir(out_images_dir)
    bridge = CvBridge()

    # Read all messages and store by timestamp
    imgs = []  # list of (t, fname)
    twists = []  # list of (t, vx, vy, wz)

    with rosbag.Bag(rosbag_path, 'r') as bag:
        for topic, msg, t in bag.read_messages(topics=[image_topic, twist_topic]):
            ts = msg.header.stamp.to_sec() if hasattr(msg, 'header') else t.to_sec()
            if topic == image_topic:
                cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                if image_scale != 1:
                    h, w = cv_img.shape[:2]
                    cv_img = cv2.resize(cv_img, (w // image_scale, h // image_scale))
                fname = f"{ts:.6f}.png"
                cv2.imwrite(str(Path(out_images_dir) / fname), cv_img)
                imgs.append((ts, fname))
            elif topic == twist_topic:
                vx = getattr(msg.linear, 'x', 0.0)
                vy = getattr(msg.linear, 'y', 0.0)
                wz = getattr(msg.angular, 'z', 0.0)
                twists.append((ts, vx, vy, wz))

    # Align by nearest timestamp
    imgs.sort(key=lambda x: x[0])
    twists.sort(key=lambda x: x[0])

    twist_ts = np.array([t for (t, _, _, _) in twists])
    rows = []
    for ts, fname in imgs:
        idx = np.searchsorted(twist_ts, ts)
        # pick nearest neighbor in time
        if idx == 0:
            nn = 0
        elif idx >= len(twist_ts):
            nn = len(twist_ts) - 1
        else:
            # choose closer of idx-1 and idx
            nn = idx - 1 if abs(twist_ts[idx - 1] - ts) <= abs(twist_ts[idx] - ts) else idx
        _, vx, vy, wz = twists[nn]
        rows.append({"fname": fname, "vx": vx, "vy": vy, "wz": wz})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Saved images to {out_images_dir} and labels to {out_csv}. Rows: {len(df)}")


# ------------------------------
# Dataset
# ------------------------------

class MaybeHFlip(object):
    def __init__(self, p=0.5): self.p = p
    def __call__(self, img):
        do = np.random.rand() < self.p
        if do:
            return transforms.functional.hflip(img), True
        return img, False

class Go1ImageTwist(Dataset):
    def __init__(self, df, paths, img_size=160, train=True):
        self.df, self.paths, self.train = df.reset_index(drop=True), paths, train
        self.resize = transforms.Resize((img_size, img_size))
        self.hflip = MaybeHFlip(p=0.5)              # <---
        self.color = transforms.RandomApply([transforms.ColorJitter(0.2,0.2,0.2)], p=0.5)
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        img = self.resize(img)
        flipped = False
        if self.train:
            img, flipped = self.hflip(img)         # <---
            img = self.color(img)
        x = self.norm(self.to_tensor(img))
        y = self.df.loc[i, ["vx","vy","wz"]].astype(float).to_numpy(np.float32)
        if flipped:
            y[1] = -y[1]    # vy -> -vy
            y[2] = -y[2]    # wz -> -wz
        return x, torch.from_numpy(y)

    def __len__(self): return len(self.df)


# ------------------------------
# Model
# ------------------------------

def build_model(backbone: str = "resnet18", pretrained: bool = True, out_dim: int = 3) -> nn.Module:
    if backbone == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        in_f = m.fc.in_features
        m.fc = nn.Sequential(
            nn.Linear(in_f, 256), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(256, out_dim)
        )
        return m
    else:
        raise ValueError("Only resnet18 backbone is implemented in this template.")


# ------------------------------
# Training utilities
# ------------------------------

def train_one_fold(model, train_idx, val_idx, dataset_train, device,
                   epochs=10, batch_size=64, lr=1e-3,
                   use_swa=False, swa_start_frac=0.7, use_tta=False,
                   es_patience=6, es_min_delta=1e-3, es_warmup=3, img_size=160):
    # Dataset
    train_ds = Subset(dataset_train, train_idx)
    val_base = Go1ImageTwist(dataset_train.df.iloc[val_idx],
                             [dataset_train.paths[i] for i in val_idx],
                             img_size=img_size, train=False)
    val_ds = Subset(val_base, range(len(val_idx)))

    dl_tr = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    dl_va = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    # Opt / Sched
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    # SWA
    swa_model = AveragedModel(model) if use_swa else None
    swa_start = int(max(1, epochs * swa_start_frac)) if use_swa else None
    swa_sched = SWALR(opt, swa_lr=lr * 0.5) if use_swa else None

    history = {"epoch": [], "train_loss": [], "val_mae": [], "val_r2": []}
    best = {"mae": float("inf"), "state": None}
    bad = 0

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = F.smooth_l1_loss(pred, yb)  # Huber（SmoothL1）
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(train_ds)

        # Validate（可選 TTA）
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for xb, yb in dl_va:
                xb = xb.to(device)
                if use_tta:
                    yhat = predict_with_tta(model, xb).cpu().numpy()
                else:
                    yhat = model(xb).cpu().numpy()
                preds.append(yhat)
                gts.append(yb.numpy())
        preds = np.concatenate(preds, axis=0)
        gts = np.concatenate(gts, axis=0)
        mae = mean_absolute_error(gts, preds)
        r2 = r2_score(gts, preds)

        # 調整學習率：SWA 前用原 sched；進 SWA 後用 swa_sched
        if use_swa and ep >= swa_start:
            swa_model.update_parameters(model)
            swa_sched.step()
        else:
            sched.step()

        print(f"[Fold] Epoch {ep:03d} | train_loss={tr_loss:.4f} | val_MAE={mae:.4f} | val_R2={r2:.4f}")

        history["epoch"].append(ep)
        history["train_loss"].append(tr_loss)
        history["val_mae"].append(mae)
        history["val_r2"].append(r2)

        # ---- Early Stopping ----
        prev_best = best["mae"]                         
        improved  = (prev_best - mae) > es_min_delta    
        if improved or ep <= es_warmup:
            if mae < prev_best:                        
                best["mae"]   = mae
                best["state"] = {k: v.cpu() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= es_patience:
                print(f"[EarlyStop] No improvement in {es_patience} epochs (min_delta={es_min_delta}). Stop at epoch {ep}.")
                break

    # 訓練結束後：若有 SWA，重算 BN 並比較 SWA 權重的驗證 MAE，選更好者
    if use_swa and swa_model is not None:
        update_bn(dl_tr, swa_model)  # 重要：BN 統計要更新
        # Evaluate SWA weights
        def eval_model(m):
            m.eval()
            preds, gts = [], []
            with torch.no_grad():
                for xb, yb in dl_va:
                    xb = xb.to(device)
                    if use_tta:
                        yhat = predict_with_tta(m, xb).cpu().numpy()
                    else:
                        yhat = m(xb).cpu().numpy()
                    preds.append(yhat)
                    gts.append(yb.numpy())
            p = np.concatenate(preds, axis=0)
            y = np.concatenate(gts, axis=0)
            return mean_absolute_error(y, p)

        mae_swa = eval_model(swa_model)
        if mae_swa <= best["mae"] + 1e-9:
            best["mae"] = mae_swa
            best["state"] = {k: v.cpu() for k, v in swa_model.state_dict().items()}

    return best, history

@torch.no_grad()
def predict_with_tta(model, xb: torch.Tensor) -> torch.Tensor:
    """
    回歸任務：對輸入做一次水平翻轉，並將 vy/wz 的符號翻回，再與原始輸出平均。
    xb: [B,3,H,W]
    return: [B,3]
    """
    y1 = model(xb)  # [B,3]
    # hflip
    xb_flip = torch.flip(xb, dims=[3])
    y2 = model(xb_flip)

    # 回歸：水平翻轉會改變側向與角速度的符號（視你的定義；這裡假設 y=[vx,vy,wz]）
    y2[..., 1] = -y2[..., 1]  # vy
    y2[..., 2] = -y2[..., 2]  # wz

    return 0.5 * (y1 + y2)

def evaluate(model, dl, device, use_tta=False):
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device)
            if use_tta:
                pred = predict_with_tta(model, xb).cpu().numpy()
            else:
                pred = model(xb).cpu().numpy()
            preds.append(pred)
            gts.append(yb.numpy())
    preds = np.concatenate(preds, axis=0)
    gts = np.concatenate(gts, axis=0)
    mae = mean_absolute_error(gts, preds)
    rmse = math.sqrt(np.mean((gts - preds) ** 2))
    r2 = r2_score(gts, preds)
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)}


# ------------------------------
# Main
# ------------------------------

def main():
    parser = argparse.ArgumentParser()
    # General
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out_dir', type=str, default='./runs')

    # Data (Folder+CSV)
    parser.add_argument('--images_dir', type=str, default=None, help='Path to images folder')
    parser.add_argument('--labels_csv', type=str, default=None, help='CSV with columns [fname, vx, vy, wz]')
    parser.add_argument('--img_size', type=int, default=256)

    # Optional: ROS bag → folder+CSV
    parser.add_argument('--rosbag', type=str, default=None)
    parser.add_argument('--image_topic', type=str, default='/camera/color/image_raw')
    parser.add_argument('--twist_topic', type=str, default='/cmd_vel')
    parser.add_argument('--extract_only', action='store_true', help='Only extract bag to folder+CSV and exit')
    parser.add_argument('--image_scale', type=int, default=2, help='Downscale factor for bag images (2=half)')

    # SWA / TTA
    parser.add_argument('--use_swa', action='store_true', help='Enable SWA in the last phase of training')
    parser.add_argument('--swa_start_frac', type=float, default=0.7, help='Start SWA at epoch = frac * epochs')
    parser.add_argument('--use_tta', action='store_true', help='Enable TTA (hflip) at validation/test time')


    # Training
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--kfold', type=int, default=5)
    parser.add_argument('--test_size', type=float, default=0.15)

    args = parser.parse_args()
    set_seed(args.seed)
    ensure_dir(args.out_dir)

    # If ROS bag provided, extract first
    if args.rosbag:
        if not args.images_dir or not args.labels_csv:
            raise ValueError("When using --rosbag you must also set --images_dir and --labels_csv for export")
        rosbag_extract_to_csv(args.rosbag, args.image_topic, args.twist_topic, args.images_dir, args.labels_csv,
                              image_scale=args.image_scale)
        if args.extract_only:
            return

    # Load folder+CSV
    if not args.images_dir or not args.labels_csv:
        raise ValueError("Please provide --images_dir and --labels_csv for folder+CSV mode.")
    df, paths = load_folder_csv(args.labels_csv, args.images_dir)

    # Optional: save numpy arrays (Task 1 deliverable)
    X_paths = np.array(paths)
    Y = df[["vx", "vy", "wz"]].to_numpy(dtype=np.float32)
    np.save(Path(args.out_dir) / 'image_paths.npy', X_paths)
    np.save(Path(args.out_dir) / 'twist.npy', Y)
    print(f"Saved Task-1 arrays: image_paths.npy ({len(X_paths)}), twist.npy {Y.shape}")

    # Build base dataset (train=True for augmentations)
    base_ds = Go1ImageTwist(df, paths, img_size=args.img_size, train=True)

    # Train/Test split
    idx_all = np.arange(len(base_ds))
    idx_tr, idx_te = train_test_split(idx_all, test_size=args.test_size, random_state=args.seed, shuffle=True)

    train_ds = Subset(base_ds, idx_tr)
    test_ds = Subset(Go1ImageTwist(df.iloc[idx_te], [paths[i] for i in idx_te], img_size=args.img_size, train=False),
                     range(len(idx_te)))

    dl_test = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # K-fold CV on the *training* split
    kf = KFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)
    fold_results = []

    for fold, (kf_tr, kf_va) in enumerate(kf.split(idx_tr), start=1):
        print(f"\n========== Fold {fold}/{args.kfold} ==========")
        tr_idx = idx_tr[kf_tr]
        va_idx = idx_tr[kf_va]

        model = build_model(backbone='resnet18', pretrained=True, out_dim=3).to(device)
        best, history = train_one_fold(
            model, tr_idx, va_idx, base_ds, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            use_swa=args.use_swa, swa_start_frac=args.swa_start_frac, use_tta=args.use_tta
        )
        fold_results.append({"fold": fold, "val_mae": best["mae"]})

        # === NEW: 保存每個 fold 的圖與 CSV ===
        fold_dir = Path(args.out_dir) / f"fold_{fold}"
        ensure_dir(fold_dir)
        save_history_csv(history, fold_dir / "history.csv")
        plot_series(history["train_loss"], f"Fold {fold} Train Loss", "Loss", fold_dir / "loss.png")
        plot_series(history["val_mae"],    f"Fold {fold} Val MAE",   "MAE",  fold_dir / "val_mae.png")
        plot_series(history["val_r2"],     f"Fold {fold} Val R2",    "R²",   fold_dir / "val_r2.png")

        # 存最佳權重
        ckpt_path = Path(args.out_dir) / f"model_fold{fold}.pt"
        torch.save(best["state"], ckpt_path)
        print(f"Saved best checkpoint for fold {fold} to {ckpt_path}")


    # Train a final model on the full training set (optional but common)
    print("\nTraining final model on full training split...")
    final_model = build_model(backbone='resnet18', pretrained=True, out_dim=3).to(device)
    inner_tr, inner_va = train_test_split(idx_tr, test_size=0.1, random_state=args.seed)
    best_final, hist_final = train_one_fold(
        final_model, inner_tr, inner_va, base_ds, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        use_swa=args.use_swa, swa_start_frac=args.swa_start_frac, use_tta=args.use_tta,
        img_size=args.img_size
    )

    # 載入最佳 final 權重
    if best_final and best_final["state"] is not None:
        final_model.load_state_dict(best_final["state"])

    # NEW: final 的圖
    final_dir = Path(args.out_dir) / "final"
    ensure_dir(final_dir)
    save_history_csv(hist_final, final_dir / "history.csv")
    plot_series(hist_final["train_loss"], "Final Train Loss", "Loss", final_dir / "loss.png")
    plot_series(hist_final["val_mae"],    "Final Val MAE",   "MAE",  final_dir / "val_mae.png")
    plot_series(hist_final["val_r2"],     "Final Val R2",    "R²",   final_dir / "val_r2.png")

    # 摘要：各 fold 最佳 val MAE
    vals = [fr["val_mae"] for fr in fold_results]
    plt.figure()
    plt.bar([f"F{fr['fold']}" for fr in fold_results], vals)
    plt.title("Best Val MAE per Fold")
    plt.ylabel("MAE")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(Path(args.out_dir) / "fold_val_mae_summary.png", dpi=160)
    plt.close()

    test_metrics = evaluate(final_model, dl_test, device, use_tta=args.use_tta)
    print("\n===== Test Metrics =====")
    print(json.dumps(test_metrics, indent=2))

    # Save artifacts
    with open(Path(args.out_dir) / 'cv_results.json', 'w') as f:
        json.dump({"folds": fold_results, "test": test_metrics}, f, indent=2)
    torch.save(final_model.state_dict(), Path(args.out_dir) / 'model_final.pt')
    print(f"Saved artifacts to {args.out_dir}")


if __name__ == '__main__':
    main()