# 浏览器相机标定页面

这是 `common-vision-studio` 下的相机标定分页面，结合了 `camera_calibration` 的棋盘格检测和 `browser_stream` 的浏览器视频流。页面可以完成实时预览、采集照片、删除指定照片、撤销最近照片、清空照片和执行标定。

## 启动

推荐从 `common-vision-studio` 目录通过主页面入口启动。Windows 或普通 USB 摄像头使用 OpenCV：

```powershell
python -m pip install -r camera_calibration_page/requirements.txt
python -m main_page.app --camera-backend opencv --camera-index 0 --host 127.0.0.1 --port 5000
```

树莓派 CSI 摄像头使用 Picamera2：

```bash
python -m main_page.app --camera-backend picamera2 --camera-index 0 --host 0.0.0.0 --port 5000
```

启动后访问：

```text
http://127.0.0.1:5000/camera-calibration/
```

树莓派或其他设备访问时，将 `127.0.0.1` 换成运行服务设备的有线或无线 IP。根路径 `/` 是主页面入口，点击“相机标定”进入本分页面。

没有摄像头时可以使用占位画面检查网页：

```powershell
python -m main_page.app --synthetic
```

## 使用步骤

1. 选择摄像头后端和分辨率，点击“应用参数”。树莓派相机使用 `picamera2`，普通 USB 摄像头通常使用 `opencv`。
2. 将棋盘格放入画面，等待页面提示识别到棋盘格。
3. 点击“保存当前帧”采集照片。右下角缩略图上的 `X` 可以删除指定照片，也可以撤销上一张或清空全部照片。
4. 采集达到最少照片数后，点击“开始标定”。
5. 页面会显示 RMS、平均重投影误差、最大重投影误差和相机内参矩阵，并可以下载 `calibration_result.npz`。

页面顶部的“返回主页面”可以回到 `/`，继续选择其他功能。

默认棋盘格为 9 x 6 个内角点，最少需要 10 张有效照片；这些参数都可以在页面中修改。

## 文件说明

- `app.py`：本分页面服务、相机采集和标定逻辑。
- `templates/`、`static/`：页面模板和前端资源。
- `data/calibration/`：网页采集的标定照片。
- `outputs/calibration_result.npz`：标定结果。

## 页面接口

所有接口都带有 `/camera-calibration` 前缀，例如：

- `GET /camera-calibration/video_feed`：MJPEG 实时预览。
- `GET /camera-calibration/api/status`：相机、角点、照片和标定状态。
- `POST /camera-calibration/api/capture`：保存当前帧。
- `DELETE /camera-calibration/api/captures/<name>`：删除指定照片。
- `DELETE /camera-calibration/api/captures/last`：撤销最近照片。
- `POST /camera-calibration/api/captures/clear`：清空照片。
- `POST /camera-calibration/api/calibrate`：异步执行标定。
- `GET /camera-calibration/api/calibration/download`：下载 NPZ 结果。
