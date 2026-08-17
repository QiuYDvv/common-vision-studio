# 通用 YOLO 模型

每个模型放在独立目录并提供 `manifest.json`：

```json
{
  "id": "example_detector",
  "model_path": ".",
  "backend": "cpp",
  "task": "detect",
  "labels": ["target"],
  "image_size": 512,
  "confidence": 0.35,
  "iou": 0.7,
  "max_detections": 100,
  "decoder": "ultralytics_detect"
}
```

`cpp` 后端要求目录中存在 `model.ncnn.param` 和 `model.ncnn.bin`。页面会先加载和预热候选模型，成功后才原子替换当前模型。
