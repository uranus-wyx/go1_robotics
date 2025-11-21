# test_preprocess_equivalence.py
import json, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# === 和部署端一致的生成器（用 preprocess.json） ===
def make_tf_from_cfg(cfg):
    ops = []
    if cfg.get("resize"):
        ops.append(transforms.Resize(cfg["resize"]))
    if cfg.get("center_crop"):
        ops.append(transforms.CenterCrop(cfg["center_crop"]))
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(cfg["normalize_mean"], cfg["normalize_std"])
    ]
    return transforms.Compose(ops)

def main(
    images_dir="data_no_ros/images",
    prep_json="runs/preprocess.json",
    sample_n=16,
    seed=42,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 讀取 preprocess.json（部署端使用的設定）
    cfg = json.load(open(prep_json))
    tf_deploy = make_tf_from_cfg(cfg)

    # --- 這裡手動寫出「訓練端」實際使用的 transform ---
    # 若你訓練用的就是 Resize(256)+CenterCrop(224)+Normalize(IMAGENET)，就照抄：
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD  = [0.229, 0.224, 0.225]
    tf_train = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

    imgs = sorted(Path(images_dir).glob("*.*"))
    if len(imgs) == 0:
        print(f"[ERR] no images under {images_dir}")
        return
    paths = random.sample(imgs, min(sample_n, len(imgs)))

    diffs = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        x_train  = tf_train(img)          # [3,H,W]
        x_deploy = tf_deploy(img)         # [3,H,W]
        diffs.append(torch.mean(torch.abs(x_train - x_deploy)).item())

    print("Checked:", len(paths), "images")
    print("avg |train - deploy| =", float(np.mean(diffs)))
    print("max |train - deploy| =", float(np.max(diffs)))

    # 粗略門檻：若 avg < 1e-6 且 max < 1e-5 幾乎可視為完全一致
    ok = (np.mean(diffs) < 1e-6) and (np.max(diffs) < 1e-5)
    print("EQUIVALENT =", ok)

if __name__ == "__main__":
    main()
