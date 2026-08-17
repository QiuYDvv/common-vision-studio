# 录制、回放与配置快照

独立页面挂载在 `/record-replay/`。它通过 `session_core/` 的旁路事件总线订阅视频帧、算法结果和串口收发，不改变原有页面的 URL、API 或启动/停止流程。

## 使用方式

1. 在“现场录制”中选择需要记录的算法模块，点击“开始录制”。
2. 继续在原来的相机、预处理、识别、导航、追踪或瞄准页面启动任务；录制页不替用户启动算法或执行器。
3. 点击“停止并保存”，系统完成 SQLite 提交、视频封装、最终配置快照和 SHA-256 校验，并把成功参数标记为最近有效预设。
4. 在会话库中回看原始视频和统一时间线；选择录像、算法与预设后可离线重跑。
5. 对同一录像和同一算法分别运行两套预设，再生成 A/B 得分和耗时报告。

离线重跑始终使用录像帧直接调用算法核心，不启动相机、串口、云台或激光。诊断得分反映运行成功率、检测稳定性和耗时；没有人工标注时不代表准确率。

## 数据目录

运行数据保存在 `record_replay_page/data/`，并由 Git 忽略：

```text
data/
├── sessions/<session_id>/
│   ├── manifest.json
│   ├── events.sqlite3
│   ├── checksums.sha256
│   ├── config/snapshot.json
│   ├── config/snapshot_end.json
│   ├── media/source*.avi
│   ├── media/processed_<module>*.avi
│   └── runs/<run_id>/
└── presets/<name>/<revision>/
```

原始帧、处理结果和串口事件都保存单调时钟纳秒时间戳。视频文件使用恒定 FPS 便于播放器兼容，精确同步关系以 SQLite 时间线为准；分辨率变化时自动创建新的视频分段。

## 配置预设

- 轻量预设包含全部页面参数、相机标定、瞄准参考、预处理配置、识别模板和世界坐标配置。
- “完整包”额外包含识别与追踪模型权重。
- `.cvconfig` 是带资源清单和 SHA-256 的 ZIP 包。导入只保存并验证，不自动应用；点击“应用”后才事务式替换资源和参数，失败会回滚。
- 视频源 URI 在快照中会脱敏。跨设备导入带认证的视频源时，需要在目标设备上重新填写凭据。
- 云台预设永远把 `laser_authorized` 强制为 `false`；离线任务不调用任何硬件输出。

## 当前离线模块

- `image_preprocess`
- `target_recognition`
- `ball_tracking`
- `aiming_target`
- `vehicle_navigation`

世界坐标参数和设备标定会进入全量快照；交互式点选测量本身不作为逐帧离线算法运行。
