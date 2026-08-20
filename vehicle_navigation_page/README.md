# 车辆视觉导航页面

独立页面 `/vehicle-navigation/` 消费 `camera_capture_page` 的共享最新帧，输出引导线中心偏差、航向角、曲率、路口、停止线、路线指令、标记目标方位/距离以及丢线搜索与恢复状态。

当前版本是诊断输出层，不导入 `gimbal_comm`，也不连接车辆电机或转向执行器。状态和健康接口均明确返回 `output_only=true`。

## 启动

在 `common-vision-studio` 目录执行：

```bash
python -B -m main_page.app --camera-backend opencv --host 0.0.0.0 --port 5000
```

无摄像头调试：

```bash
python -B -m main_page.app --synthetic --camera-backend opencv --port 5000
```

浏览器访问 `http://127.0.0.1:5000/vehicle-navigation/`。页面默认不启动消费者线程；点击“启动”后才复用共享相机。

## 输出坐标约定

车辆坐标使用 X 向前、Y 向左：

- `center_offset_norm` 和 `center_offset_m`：线路中心位于车辆左侧时为正。
- `heading_error_rad/deg`：线路航向向左时为正。
- `curvature_norm` 和 `curvature_per_m`：左弯为正。
- `target.bearing_rad/deg`：目标位于车头左侧时为正。

没有地面米制标定时，米制偏差、曲率和停止线距离保持 `null`。没有匹配分辨率的相机标定或已知目标尺寸时，目标距离保持 `null`。

## 算法

快速几何流水线使用 OpenCV：

1. ROI 或四点鸟瞰变换；
2. 深色线、浅色线或自动极性 Otsu 分割；
3. 连通区域过滤与由近及远的线路采样；
4. Huber IRLS 鲁棒二次拟合，输出内点率并抑制离群采样；
5. 在前视点计算中心偏差、航向角和曲率；
6. 横向结构检测路口分支与停止线；
7. 多帧确认事件，状态机输出路线指令、丢线搜索和恢复状态。

中心线还经过时序平滑与突变二次确认：单帧假线会设置 `temporally_stable=false` 并禁止 `control_allowed`，连续一致的新路径才能接管。

低频语义流水线在独立后台任务中复用 `recognition_core` 的 QR、ArUco 和 AprilTag 识别器，不阻塞快速线路几何。网页组合调试图默认限制为 12 FPS，避免 JPEG 编码拖慢几何结果更新。定位标记设置实际边长并且相机标定匹配时，使用 PnP 输出距离；否则只输出相对方位。

## 安全门控

默认设置：

- `require_calibration=true`；
- `require_metric_perspective=true`；
- `perspective_enabled=false`；
- 地面宽度和深度为 `0`。

因此首次运行可以查看归一化诊断，但 `control_allowed` 必然为 `false`。完成相机标定、设置四个鸟瞰源点和地面覆盖尺寸后，且线路与导航状态有效时才可能变为 `true`；即便变为 `true`，当前版本仍不会发送车辆控制。

## 路线与状态机

路线只能由 `left`、`right`、`straight` 组成。视觉输出 `available_directions`，状态机根据外部路线队列选择 `command`，不会仅凭图像任意决定转向。

丢线状态依次为短时保持、`lost_search`、`recovery`；搜索超过配置时间后进入 `fault` 并输出 `stop`。搜索方向来自最后一次可靠的线路偏差。

## API

- `GET /vehicle-navigation/api/status`
- `GET /vehicle-navigation/api/results/latest`
- `GET /vehicle-navigation/api/health`
- `POST /vehicle-navigation/api/start`
- `POST /vehicle-navigation/api/stop`
- `POST /vehicle-navigation/api/reset`
- `POST /vehicle-navigation/api/settings`
- `POST /vehicle-navigation/api/route`
- `GET /vehicle-navigation/video_feed`

路线示例：

```json
{"commands": ["left", "straight", "right"]}
```

## 当前边界

- 首版针对室内引导线和结构清晰的赛道；复杂室外道路需要增加轻量车道分割后端。
- 同色横向引导线既可能表示停止线，也可能是十字分支，实际赛道应通过线宽、标志或路线规则进一步约束。
- 通用交通标志 YOLO 需要单独的车辆标志模型；当前内置目标为 QR、ArUco 和 AprilTag。
- 灰度传感器、车辆串口、速度控制、下位机看门狗和硬件急停不属于本页面，后续应作为独立服务接入。

## 测试

```bash
python -m pytest vehicle_navigation_page/tests -q
```

测试覆盖直线、左右偏差、曲线、路口/停止线确认、安全门控、路线选择、丢线恢复、异步语义调度、调试画面和页面 API。
