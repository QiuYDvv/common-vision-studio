# 桌面钢球追踪模板

本程序不依赖 Flask、浏览器或 MJPEG 推流，直接在桌面窗口显示完整视觉处理流程：

`OpenCV 摄像头 → 畸变矫正 → ROI/背景校正/Gamma/CLAHE → 原生 NCNN → 光流/圆拟合追踪 → 安全云台控制 → cv2.imshow`

检测器和原生扩展复用 `ball_tracking_page/core/`。串口协议和安全输出循环复用 `gimbal_comm/` 与 `gimbal_control_page/`。

Linux USB 摄像头使用 `CAP_V4L2` 并优先请求 `MJPG`，减少高分辨率采集时的 USB 带宽占用。

## 树莓派运行

在 `common-vision-studio` 目录执行：

```bash
python -m ball_tracking_desktop --config ball_tracking_desktop/config/default.json
```

默认配置为 dry-run，不会驱动云台。启用真实控制必须显式执行：

```bash
python -m ball_tracking_desktop --enable-control --gimbal-port /dev/serial0
```

树莓派端必须已有原生 `_ncnn_cpp` 扩展和 `ball_tracking_page/models/balls_ncnn_model/` 模型目录。请在 ARM64 树莓派上使用现有的 `ball_tracking_page/cpp/build.sh` 编译扩展，不要将 Windows 的 `.pyd` 文件复制到树莓派。

## 键盘操作

- `q` 或 `Esc`：停止处理，执行急停并关闭串口。
- `Space`：暂停或恢复处理。
- `r`：重置检测器和光流缓存。
- `e`：在窗口保持打开的情况下锁存急停。

`cv2.imshow()` 需要树莓派桌面、HDMI 图形会话或 VNC 会话。纯 SSH 无图形环境只能使用 `--no-display --max-frames N` 做无头冒烟测试。

## 标定和模型路径

默认配置从 `camera_calibration_page/outputs/` 读取相机标定 NPZ，从 `ball_tracking_page/models/` 读取 NCNN 模型。`assets/` 下的目录用于可选的设备本地文件，并已加入 Git 忽略规则。
