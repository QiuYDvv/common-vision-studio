# 视觉算法商业验证手册（中文）

本项目将“代码回归通过”与“算法效果通过”分开。`pytest` 证明接口、边界和状态机未回归；只有带人工真值的 `common-vision-eval` 报告才能证明准确率、精度和闭环稳定性。

## 数据分割与采集

- 按录像会话分割训练/调参集、验证集和最终现场验收集，禁止同一段视频拆帧后跨集泄漏。
- 保留原始视频、标注版本、设备序列号、相机/镜头、分辨率/FPS、曝光和软件版本。
- 钢球必须覆盖 `contact`、`occlusion`、`reflection`、`edge`、`high_speed`、`blur`、`exposure`。
- 瞄准必须覆盖 `center`、`ring`、`target_loss`、`laser_loss`，并在真实激光/云台闭环下录制。
- 导航必须覆盖 `straight`、`curve`、`intersection`、`stop_line`、`line_loss`。
- 通用识别必须覆盖 `distance`、`angle`、`reflection`、`motion_blur`、`partial_occlusion`。

## JSONL 标注契约

每行一帧，坐标使用原始去畸变图像坐标，时间使用单调时钟秒。以下是最小示例（实际文件不应换行一条 JSON）。

### 钢球

```json
{"timestamp":1.02,"latency_ms":31.4,"scenario":"occlusion","ground_truth":[{"id":"ball-1","center_px":[521.2,306.8],"center_world_cm":[12.4,8.1],"radius_px":23.1}],"predictions":[{"track_id":7,"center_px":[520.9,307.0],"center_world_cm":[12.35,8.12],"radius_px":23.0}]}
```

### A4 瞄准

```json
{"trial_id":"center-03","timestamp":5.20,"latency_ms":28.0,"scenario":"center","hardware_closed_loop":true,"target_changed":false,"error_px":[1.2,-0.8],"error_mm":[0.7,-0.5],"locked":true}
```

### 车辆导航

```json
{"timestamp":2.00,"latency_ms":22.0,"scenario":"curve","ground_truth":{"center_offset_m":0.031,"heading_error_rad":0.08,"event":"none"},"prediction":{"center_offset_m":0.034,"heading_error_rad":0.075,"event":"none"}}
```

### 通用识别

```json
{"timestamp":3.0,"latency_ms":35.0,"scenario":"angle","ground_truth":[{"category":"aruco","bbox":[100,80,180,160]}],"predictions":[{"category":"aruco","bbox":[101,79,179,161],"pose":{"reprojection_error_px":0.8}}]}
```

## 生成验收报告

```bash
common-vision-eval ball annotations/ball.jsonl --output reports/ball.json --strict
common-vision-eval aiming annotations/aiming.jsonl --output reports/aiming.json --strict
common-vision-eval navigation annotations/navigation.jsonl --output reports/navigation.json --strict
common-vision-eval recognition annotations/recognition.jsonl --output reports/recognition.json --strict
```

`--strict` 在任一指标失败或必要标注/场景缺失时返回退出码 2，可直接用于发布 CI 门禁。默认商业门限包括：

| 模块 | 默认硬门限 |
| --- | --- |
| 钢球 | Precision/Recall ≥ 0.95；世界坐标球心 P95 ≤ 1 cm；ID 切换 ≤ 5/1000 匹配；重获 P95 ≤ 200 ms；延迟 P95 ≤ 80 ms；坐标更新 ≥ 30 Hz |
| A4 瞄准 | 实机闭环数据 100%；稳态误差 P95 ≤ 5 mm；调节 P95 ≤ 1 s；锁定率 ≥ 0.90；延迟 P95 ≤ 80 ms |
| 导航 | 横向误差 P95 ≤ 5 cm；事件 F1 ≥ 0.90；恢复成功率 ≥ 0.95；延迟 P95 ≤ 80 ms |
| 识别 | Precision/Recall ≥ 0.90；位姿重投影 P95 ≤ 3 px；延迟 P95 ≤ 80 ms |

门限可使用 `--thresholds thresholds.json` 覆盖，但改动必须记录客户场景、批准人和原因，不得为了让报告变绿而临时降低。

## 准入结论

只有四个模块的报告 `passed=true`、相机标定 `quality_pass=true`、模型及授权齐全，且实机安全/压力清单签字后，才能对对应硬件组合声明“算法效果商业验收通过”。
