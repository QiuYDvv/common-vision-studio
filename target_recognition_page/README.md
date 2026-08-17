# 通用目标识别页面

该页面在不改变现有钢球追踪、A4 瞄准和云台页面接口的前提下，提供统一的目标识别入口。页面复用 `camera_capture_page` 的最新帧服务，识别结果统一包含目标类别、中心坐标、边界框、置信度、姿态、距离和采集时间戳。

## 访问

使用主入口启动服务：

```bash
python -B -m main_page.app --camera-backend opencv --host 0.0.0.0 --port 5000
```

浏览器访问：

```text
http://127.0.0.1:5000/target-recognition/
```

进入页面不会自动占用摄像头。点击“启动识别”后，页面复用已经运行的共享相机；如果相机未运行，则启动共享采集服务。停止识别只停止本页消费者线程，不关闭可能正在被其他页面使用的摄像头。

## 内置识别器

- `color`：HSV 色块和按 X/Y 方向排列的颜色顺序。
- `shape`：圆、矩形、三角形和十字轮廓。
- `character`：数字 `0-9`、大写字母 `A-Z` 的轻量字形模板基线。
- `qr`：单个或多个 QR Code，返回解码内容和四角。
- `fiducial`：ArUco 与 AprilTag，配置物理边长和相机标定后返回姿态及距离。
- `template`：JSON 清单驱动的多尺度模板匹配。
- `yolo`：注册模型的后台预热和原子切换；失败时继续使用旧模型。

字符识别当前面向清晰、分离的单字符卡片，不等同于任意场景全文 OCR。普通模板匹配适合尺度和旋转变化有限的目标。

## 统一结果

最新结果接口：

```text
GET /target-recognition/api/results/latest
```

每个目标至少具有：

```json
{
  "target_id": "track-1",
  "category": "shape.circle",
  "center": {"x": 320.0, "y": 180.0, "unit": "pixel"},
  "bbox": {"x_min": 280.0, "y_min": 140.0, "x_max": 360.0, "y_max": 220.0},
  "confidence": 0.94,
  "pose": null,
  "distance_m": null,
  "timestamp": 1785168123.125,
  "recognizer": "shape",
  "attributes": {}
}
```

没有相机标定、目标物理尺寸或可靠角点时，`pose` 和 `distance_m` 必须为 `null`，不会用零值冒充有效测量。

## 主要 API

- `POST /api/start`、`POST /api/stop`：启停本页识别线程。
- `GET /api/status`：相机、识别器、模型和最新结果状态。
- `GET /api/capabilities`：后端能力与健康状态。
- `POST /api/settings`：启停识别器并调整检测周期。
- `POST /api/resources/reload`：重新加载标定、模板清单和模型注册表。
- `GET /api/models`：列出注册模型和当前模型。
- `POST /api/models/activate`：异步加载、预热并切换模型。

模板和模型清单格式分别见 `reference_templates/README.md` 和 `models/README.md`。
