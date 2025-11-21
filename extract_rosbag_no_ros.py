#!/usr/bin/env python3
from pathlib import Path
import numpy as np, pandas as pd, cv2
from rosbags.highlevel import AnyReader

# === 路徑與 topic 設定 ===
BAG = Path('/Users/yuni/Robotics/2025-10-10-16-32-26.bag')
IMAGE_TOPIC = '/camera/image_raw'        # 依你的 bag 實際影像 topic
TWIST_TOPIC = '/cairo/robodog_move'      # 已確認是 geometry_msgs/Twist
OUT_DIR = Path('./data_no_ros')
OUT_IMG = OUT_DIR / 'images'
OUT_CSV = OUT_DIR / 'labels.csv'
OUT_IMG.mkdir(parents=True, exist_ok=True)

def decode_image_msg(msg, msgtype):
    """
    盡量穩健地把 sensor_msgs/Image 或 CompressedImage 解成 OpenCV BGR 圖。
    """
    # sensor_msgs/Image：有 height/width/step
    if hasattr(msg, 'height') and hasattr(msg, 'width') and hasattr(msg, 'step'):
        H, W, STEP = int(msg.height), int(msg.width), int(msg.step)
        data = np.frombuffer(msg.data, dtype=np.uint8)

        # 估測 channels
        channels = STEP // max(W, 1) if STEP and W else 3
        try:
            arr = data.reshape(H, W, channels)
        except Exception as e:
            raise RuntimeError(f'Image reshape failed: H={H}, W={W}, step={STEP}, len={len(data)}') from e

        enc = getattr(msg, 'encoding', '').lower()
        if enc == 'rgb8' and channels == 3:
            img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        elif enc in ('bgr8', '') and channels == 3:
            img = arr
        elif enc == 'rgba8' and channels == 4:
            img = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        elif enc == 'bgra8' and channels == 4:
            img = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        else:
            # 不識別就嘗試轉成 BGR
            img = arr if channels in (1, 3) else cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return img

    # sensor_msgs/CompressedImage：用 imdecode
    buf = np.frombuffer(getattr(msg, 'data', b''), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError('Failed to decode CompressedImage.')
    return img


images, twists = [], []
with AnyReader([BAG]) as reader:
    conns = {c.topic: c for c in reader.connections}

    # 列出所有 topics（第一次跑可觀察，之後可以註解掉）
    print('Available topics:')
    for t, c in conns.items():
        print(f'  {t:40s} : {c.msgtype}')

    assert IMAGE_TOPIC in conns, f'No topic {IMAGE_TOPIC}'
    assert TWIST_TOPIC in conns, f'No topic {TWIST_TOPIC}'

    c_img = conns[IMAGE_TOPIC]
    c_tw  = conns[TWIST_TOPIC]

    # ===== 讀影像，使用 messages() 回傳的 ts_ns 做時間戳（單位：秒） =====
    for _, ts_ns, raw in reader.messages([c_img]):
        msg = reader.deserialize(raw, c_img.msgtype)
        img = decode_image_msg(msg, c_img.msgtype)
        ts = ts_ns * 1e-9
        fname = f'{ts:.6f}.png'
        cv2.imwrite(str(OUT_IMG / fname), img)
        images.append((ts, fname))

    # ===== 讀 Twist，同樣用 ts_ns =====
    for _, ts_ns, raw in reader.messages([c_tw]):
        msg = reader.deserialize(raw, c_tw.msgtype)
        ts = ts_ns * 1e-9
        vx = getattr(msg.linear, 'x', 0.0)
        vy = getattr(msg.linear, 'y', 0.0)
        wz = getattr(msg.angular, 'z', 0.0)
        twists.append((ts, vx, vy, wz))

# Debug：檢查是否有非零
print(f"[DEBUG] twists msgs: {len(twists)}")
if twists:
    arr = np.array(twists)[:, 1:].astype(float)
    vx_abs = np.abs(arr[:, 0]).sum()
    vy_abs = np.abs(arr[:, 1]).sum()
    wz_abs = np.abs(arr[:, 2]).sum()
    print(f"[DEBUG] sum|vx|={vx_abs:.4f}, sum|vy|={vy_abs:.4f}, sum|wz|={wz_abs:.4f}")
    print(f"[DEBUG] min/max vx=({arr[:,0].min():.3f},{arr[:,0].max():.3f}), wz=({arr[:,2].min():.3f},{arr[:,2].max():.3f})")
    pd.DataFrame([{"t": t, "vx": vx, "vy": vy, "wz": wz} for (t, vx, vy, wz) in twists]) \
        .to_csv(OUT_DIR / "twist_only.csv", index=False)
    print(f"[DEBUG] wrote {OUT_DIR/'twist_only.csv'}")

# ===== 依最近時間戳對齊 =====
images.sort(key=lambda x: x[0])
twists.sort(key=lambda x: x[0])
t_ts = np.array([t for t, _, _, _ in twists], dtype=float)

rows = []
for ts, fname in images:
    idx = np.searchsorted(t_ts, ts)
    if idx == 0:
        nn = 0
    elif idx >= len(t_ts):
        nn = len(t_ts) - 1
    else:
        nn = idx - 1 if abs(t_ts[idx - 1] - ts) <= abs(t_ts[idx] - ts) else idx
    _, vx, vy, wz = twists[nn]
    rows.append({'fname': fname, 'vx': vx, 'vy': vy, 'wz': wz})

df = pd.DataFrame(rows)
OUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_CSV, index=False)
print(f"Saved {len(df)} rows → {OUT_CSV}")
