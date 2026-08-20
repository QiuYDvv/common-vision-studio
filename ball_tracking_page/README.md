# 钢球检测追踪页面

本页面将混合检测算法接入 `common-vision-studio`：YOLO 周期校正，非校正帧使用金字塔 LK 光流更新坐标；检测帧同时保留框关联、圆形 RANSAC 精修和缓存复用逻辑。模型推理和圆拟合分别支持 Python 回退与可选的 C++ 原生后端。

## 启动

在 `common-vision-studio` 目录执行：

```powershell
python -m pip install -r requirements.txt
python -m main_page.app --camera-backend opencv --host 0.0.0.0 --port 5000
```

树莓派当前验证的是 USB `/dev/video0`，使用 `opencv` 后端；CSI 摄像头再切换到 `picamera2`。

访问：

```text
http://127.0.0.1:5000/ball-tracking/
```

没有硬件时可以使用：

```powershell
python -m main_page.app --synthetic --camera-backend opencv --port 5000
```

## 模型

默认模型路径为 `ball_tracking_page/models/balls_ncnn_model/`。部署时需要复制完整的 NCNN 导出目录，至少包含 `model.ncnn.param`、`model.ncnn.bin` 和 `metadata.yaml`。也可以通过网页参数或主入口的 `--tracking-model` 指定其他路径。

模型路径不存在时，启动接口会返回 HTTP 409，并保持追踪线程和共享摄像头关闭；先安装模型或修正路径后再启动。

## C++ 后端

树莓派应在目标设备的虚拟环境中编译扩展，不要复制 Windows 的 `.pyd` 文件：

```bash
python -m pip install -r requirements-dev.txt
bash ball_tracking_page/cpp/build.sh
```

编译成功后，使用原生 NCNN 和原生圆拟合启动：

```bash
python -m main_page.app \
  --camera-backend opencv \
  --host 0.0.0.0 \
  --port 5000 \
  --tracking-ncnn-backend cpp \
  --tracking-ncnn-threads 2 \
  --tracking-circle-backend cpp
```

`ball_tracking_page/cpp/` 使用 CMake、Ninja、pybind11 和 NCNN。C++ NCNN 负责预处理后的模型推理、过滤和 NMS；圆拟合的 ROI、Canny、Sobel 仍由 Python/OpenCV 执行，RANSAC 和质量检查由 C++ 执行。扩展未编译时可以继续选择 `ultralytics`/`python` 回退路径。

网页也可以直接切换 `NCNN 后端`、`NCNN 线程` 和 `圆拟合后端`。状态接口会返回 `native_backends`，结果中的 `timings` 包含模型加载、模型调用、预处理、推理、后处理、关联、圆拟合、缓存和光流耗时。

## 追踪语义

`tracked` 结果表示光流更新，`detected` 结果表示 YOLO 校正帧。检测器使用运动预测、全局最小代价关联、歧义拒绝和短时遮挡保留生成跨帧稳定 `track_id`。新目标经连续命中后才进入 `confirmed`；圆拟合几何或测量置信度不达标时，即使保留 ID 也不会标记 `tracking_valid`。

圆精修使用自适应 Canny、尺度相关内点门限、RANSAC 后鲁棒几何优化，并同时检查总弧度、连续弧度、残差和边缘强度。控制结果默认 80 ms 过期，云台输出目标 50 Hz。
