#!/usr/bin/env python3
# run_ensemble_folder.py
import os, math, argparse, csv, glob
import torch
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms, models

# ---------- 你的模型 ----------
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

# ---------- Dataset：單資料夾所有圖片 ----------
class ImageFolderFlat(Dataset):
    def __init__(self, img_dir, patterns=("*.jpg","*.jpeg","*.png","*.bmp"), transform=None, return_path=True):
        self.paths = []
        for pat in patterns:
            self.paths.extend(glob.glob(os.path.join(img_dir, pat)))
        self.paths = sorted(self.paths)  # 確保可重現
        if len(self.paths) == 0:
            raise FileNotFoundError(f"No images found under {img_dir}")
        self.t = transform
        self.return_path = return_path
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        p = self.paths[i]
        img = Image.open(p).convert("RGB")
        x = self.t(img) if self.t else img
        return (x, p) if self.return_path else x

def make_test_transform():
    # 與 ImageNet/ResNet18 相容；請與你訓練時的前處理一致
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

# ---------- 集成聚合 ----------
def aggregate_preds(fold_outputs, mode="mean", trim_p=0.1, eps=1e-9):
    """
    fold_outputs: Tensor [n_folds, B, C]
    """
    if mode == "mean":
        return fold_outputs.mean(dim=0)
    if mode == "median":
        return fold_outputs.median(dim=0).values
    if mode == "tmean":
        sorted_vals, _ = torch.sort(fold_outputs, dim=0)
        n = sorted_vals.size(0)
        k = int(math.floor(n * trim_p))
        if 2*k >= n:
            return sorted_vals.median(dim=0).values
        trimmed = sorted_vals[k:n-k, :, :]
        return trimmed.mean(dim=0)
    if mode == "gmean":
        if torch.any(fold_outputs <= 0):
            raise ValueError("gmean 需要所有預測 > 0")
        return torch.exp(torch.log(fold_outputs + eps).mean(dim=0))
    raise ValueError(f"Unknown mode: {mode}")

@torch.no_grad()
def predict_ensemble_cpu(make_model, fold_paths, loader, agg_mode="mean", trim_p=0.1):
    device = torch.device("cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    models_ = []
    for p in fold_paths:
        m = make_model().to(device)
        state = torch.load(p, map_location=device)
        sd = state["model"] if isinstance(state, dict) and "model" in state else state
        m.load_state_dict(sd, strict=True)
        m.eval()
        models_.append(m)

    all_preds = []
    for batch in loader:
        xb = batch[0] if isinstance(batch, (list, tuple)) else batch
        xb = xb.to(device)
        outs = []
        for m in models_:
            y = m(xb)  # [B, C]
            outs.append(y.cpu())
        outs = torch.stack(outs, dim=0)        # [n_folds, B, C]
        agg = aggregate_preds(outs, mode=agg_mode, trim_p=trim_p)  # [B, C]
        all_preds.append(agg)
    preds = torch.cat(all_preds, dim=0).numpy()  # [N, C]
    return preds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", type=str, default="./data_no_ros/images", help="資料夾路徑")
    ap.add_argument("--fold_paths", type=str, nargs="+",
                    default=[f"runs/model_fold{i}.pt" for i in range(1,6)],
                    help="各折權重檔路徑")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--agg", type=str, default="mean", choices=["mean","median","tmean","gmean"])
    ap.add_argument("--trim_p", type=float, default=0.1, help="tmean 雙尾截尾比例")
    ap.add_argument("--out_csv", type=str, default="preds.csv")
    ap.add_argument("--out_npy", type=str, default="preds.npy")
    ap.add_argument("--out_dim", type=int, default=3, help="輸出維度，需與訓練一致")
    args = ap.parse_args()

    # Dataset / Loader
    ds = ImageFolderFlat(args.img_dir, transform=make_test_transform(), return_path=True)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=False)

    # 推論
    def make_model_():
        return build_model(out_dim=args.out_dim)
    preds = predict_ensemble_cpu(make_model_, args.fold_paths, loader, agg_mode=args.agg, trim_p=args.trim_p)

    # 輸出
    # 存 CSV（含檔名）
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        header = ["filename"] + [f"y{i+1}" for i in range(preds.shape[1])]
        w.writerow(header)
        for (_, path), vec in zip(ds, preds):
            w.writerow([path] + list(map(float, vec)))
    # 同時存 NPY（純數據）
    np.save(args.out_npy, preds)
    print(f"Saved: {args.out_csv}, {args.out_npy} | total images = {len(ds)}")

if __name__ == "__main__":
    main()