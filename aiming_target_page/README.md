# A4 靶纸瞄准页面

该页面将 `aiming_target` 的靶框检测、A4 平面映射、靶心/时间圆环规划、激光参考点、激光光斑检测和二维 PD 控制迁移到 `common-vision-studio`。

## 启动

在 `common-vision-studio` 目录执行：

```bash
python -m main_page.app --camera-backend opencv --host 0.0.0.0 --port 5000
```

树莓派 CSI 摄像头使用：

```bash
python -m main_page.app --camera-backend picamera2 --host 0.0.0.0 --port 5000
```

浏览器访问 `/aiming-target/`，页面默认不启动摄像头，点击“启动”后才开始处理共享采集帧。

## 当前安全边界

- 页面启动后复用主入口创建的 `GimbalControlService`，只提交归一化控制量；通信、心跳、急停和过期失效由服务负责。
- 未找到相机标定或激光参考文件时，页面仍可显示靶框和目标，但 `control_allowed` 默认是 `false`。
- `allow_reference_fallback` 默认关闭；启用实时光斑检测后，检测失败不会自动使用旧参考点驱动控制。
- 激光授权默认关闭，云台清除急停仍需在 `/gimbal-comm/` 页面显式确认。
- MCU 仍必须实现独立心跳看门狗、限位、硬件急停和激光互锁。
- 靶框需通过边框/内部对比度、角度、对边比和单应退化门控，并连续两帧确认；角点突跳只保留诊断画面，不下发控制。
- 激光点使用亮度加权亚像素质心和最低置信度；PD 输出带斜率限制和锁定/解锁迟滞。

## 文件

- `core/`：纯视觉算法和标定加载器
- `app.py`：共享摄像头适配、后台处理线程和 Flask API
- `config/`：设备本地激光参考标定文件，默认不提交
- `tests/`：算法和服务测试
