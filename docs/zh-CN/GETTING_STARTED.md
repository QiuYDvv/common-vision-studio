# 快速开始

[English](../GETTING_STARTED.md)

安装 Python 3.11 或更高版本：

```bash
python -m pip install common-vision-studio
common-vision --demo
```

打开 <http://127.0.0.1:5000>。Demo 会覆盖真实摄像头、网络流、模型、监听地址和
串口设置，使用合成画面、进程内模拟云台和临时数据目录，激光授权始终关闭。

源码开发使用 `python -m pip install -e ".[dev]"`。真实部署使用
`common-vision-studio[production]`，通过 `--data-dir` 或
`COMMON_VISION_DATA_DIR` 指定持久数据目录，并先运行 `common-vision-doctor`。

Windows 默认选择 OpenCV 摄像头后端，可直接试用 USB 摄像头：

```powershell
common-vision-doctor
common-vision --camera-index 0
```

树莓派 CSI 摄像头请显式添加 `--camera-backend picamera2`。

旧源码目录中的设备数据不会自动移动。可以暂时把 `COMMON_VISION_DATA_DIR`
设置为旧项目根目录，再按 Doctor 提示复制到新的应用数据目录。
