# 桌面版 A4 目标靶视觉模板

这是不依赖浏览器的 A4 靶纸视觉集成入口，处理链为：

```text
摄像头 -> 畸变矫正 -> ROI/光照预处理 -> A4 靶框检测与跟踪
        -> 单应性目标映射 -> 激光检测 -> PD 控制 -> 云台串口
        -> OpenCV 桌面窗口
```

新目录只包含桌面集成层，A4 算法复用 `aiming_target_page.core`，串口协议复用 `gimbal_comm`，不会复制网页服务代码。

## 启动

在 `common-vision-studio` 目录执行：

```bash
python -m a4_vision_desktop.main \
  --camera-backend opencv \
  --camera-index 0 \
  --calibration a4_vision_desktop/profiles/camera_calibration.npz
```

树莓派 CSI 摄像头：

```bash
python -m a4_vision_desktop.main \
  --camera-backend picamera2 \
  --calibration a4_vision_desktop/profiles/camera_calibration.npz
```

启用云台前需要确认串口和下位机遥测：

```bash
python -m a4_vision_desktop.main \
  --camera-backend opencv \
  --port /dev/serial0 \
  --enable-gimbal \
  --calibration a4_vision_desktop/profiles/camera_calibration.npz
```

默认不会启用云台，也不会打开激光。激光输出还需要同时显式传入 `--authorize-laser --laser-on`。未找到标定文件、分辨率不匹配、靶框丢失或结果不满足安全条件时，控制输出保持禁用。

使用 `--synthetic` 可以在没有摄像头时生成简单 A4 靶框；使用 `q` 或 `Esc` 退出，使用 `e` 发送急停。

树莓派必须在本地桌面会话运行 `cv2.imshow()`；只有 SSH 终端而没有图形显示环境时，请使用 `--no-display` 做无窗口烟测。
