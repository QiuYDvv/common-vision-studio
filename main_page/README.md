# 公共视觉功能主页面

这是 `common-vision-studio` 的网站入口，负责提供根路径 `/` 和注册各个功能页面。

## 启动

在 `common-vision-studio` 目录执行。Windows 或普通 USB 摄像头使用 OpenCV：

```powershell
python -m pip install -r requirements.txt
python -m main_page.app --camera-backend opencv --camera-index 0 --host 127.0.0.1 --port 5000
```

树莓派 CSI 摄像头使用 Picamera2：

```bash
python -m main_page.app --camera-backend picamera2 --camera-index 0 --host 0.0.0.0 --port 5000
```

追踪页可选使用树莓派本机编译的 C++ 后端：

```bash
python -m main_page.app --camera-backend opencv --host 0.0.0.0 --port 5000 \
  --tracking-ncnn-backend cpp --tracking-ncnn-threads 2 --tracking-circle-backend cpp
```

浏览器访问：

```text
http://127.0.0.1:5000/
```

主页面当前提供十一个入口：

- `/camera-calibration/`：采集棋盘格照片并计算相机内参。
- `/camera-capture/`：测试摄像头采集帧率、读取延迟和估算丢帧。
- `/video-source/`：统一选择 USB/CSI、视频文件、RTSP、MJPEG 或 UDP 图传，显示链路指标并自动重连。
- `/image-preprocess/`：调试 ROI、背景校正、Gamma 和 CLAHE。
- `/world-measurement/`：标定安装外参，并输出像素对应的车辆/场地坐标、距离、角度和位姿。
- `/target-recognition/`：统一识别色块、轮廓、字符、QR、AprilTag/ArUco、模板和 YOLO 目标。
- `/vehicle-navigation/`：输出引导线偏差、航向、曲率、路口、停止线、目标方位和丢线恢复状态。
- `/ball-tracking/`：使用 YOLO 和光流追踪钢球位置。
- `/aiming-target/`：检测 A4 靶纸、规划靶心/圆环目标并输出视觉控制诊断。
- `/gimbal-comm/`：测试串口、心跳、控制输出、遥测和急停。
- `/record-replay/`：同步录制原始/处理视频和串口数据，离线回放算法并比较参数结果。

主入口启动时不会自动占用视频源；进入功能页面后，再点击页面中的启动按钮。共享视频源使用消费者租约，最后一个消费者退出后才自动释放。算法页面只保留最新帧，切源或重连会增加连接代次并使旧结果过期。

树莓派 GPIO 14/15 的串口默认为 `/dev/serial0`，Windows 本地调试默认为 `COM3`：

```bash
python -m main_page.app --camera-backend opencv --gimbal-port /dev/serial0
python -m main_page.app --synthetic --camera-backend opencv --gimbal-port COM3
```

后续功能应在独立目录中实现 Blueprint，再由 `main_page/app.py` 注册。

世界坐标页面默认读取 `camera_calibration_page/outputs/calibration_result.npz`，设备本地安装外参写入 `world_measurement_page/profiles/default.json`。可使用 `--world-calibration` 和 `--world-profile` 覆盖路径。
