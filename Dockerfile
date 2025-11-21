FROM ros:noetic-perception

# 系統工具 + rosbag/roslaunch + Python OpenCV 綁定與必要動態庫
RUN apt-get update && apt-get install -y \
    ros-noetic-rosbag ros-noetic-roslaunch \
    python3-pip python3-opencv \
    libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Python 套件：用 PyTorch 的 CPU index 只裝 torch/vision，其它用預設 PyPI
RUN pip3 install --no-cache-dir --upgrade pip
RUN pip3 install --no-cache-dir numpy pillow
RUN pip3 install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

WORKDIR /ws