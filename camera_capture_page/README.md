# 相机采集测试

浏览器页面用于测试 USB 或 CSI 摄像头的基础采集能力。

## 页面

从主页面进入，或直接访问：

```text
http://127.0.0.1:5000/camera-capture/
```

页面启动后显示实时预览、实际 FPS、读取延迟、帧间隔、估算丢帧和读取失败数，并可保存或删除采集图像。控制状态表同时显示分辨率、FPS、曝光、白平衡和增益的模式、请求值及设备实际值；未启动时实际值为空，不支持的控制会标记为“不支持”。丢帧数根据目标 FPS 与相邻成功帧的时间间隔估算，不能替代摄像头驱动提供的硬件帧计数。

采集线程会在连续读取失败达到 5 次后释放旧句柄，按 1 秒间隔重新尝试打开摄像头。等待期间会发布占位画面，并通过状态接口报告 `reconnecting` 和 `reconnect_count`。

## 参数

- `Picamera2 / CSI`：树莓派 CSI 摄像头。
- `OpenCV / USB`：USB 摄像头或 OpenCV 可访问的其他设备。
- OpenCV 后端优先请求 MJPG，避免 USB 摄像头在 YUYV 模式下因带宽限制降到低帧率。
- 曝光使用 Picamera2 的微秒或 OpenCV 后端值；白平衡使用色温 K；具体支持范围由摄像头驱动决定。
- 曝光、白平衡和增益填 `0` 时使用自动模式。

## 运行

在 `common-vision-studio` 目录执行。Windows 或普通 USB 摄像头使用 OpenCV：

```powershell
python -m main_page.app --camera-backend opencv --camera-index 0 --host 127.0.0.1 --port 5000
```

树莓派 CSI 摄像头使用 Picamera2：

```bash
python -m main_page.app --camera-backend picamera2 --camera-index 0 --host 0.0.0.0 --port 5000
```

无摄像头时使用主入口的合成帧模式：

```powershell
python -m main_page.app --synthetic --camera-backend opencv --port 5000
```
