# Changelog

All notable changes to this project are documented in this file.

## 1.2.0 - 2026-08-18

### Open-source release

- Added the safe `common-vision --demo` entry point with synthetic video, isolated temporary data, and an in-process gimbal transport.
- Moved mutable calibration, capture, profile, model, and replay paths under a configurable application data directory.
- Consolidated package metadata and dependencies in `pyproject.toml`, with separate production and inference extras.
- Added bilingual onboarding, community health files, automated CI, GitHub Releases, and PyPI Trusted Publishing.
- Hardened deterministic release packaging so only version-controlled source files can enter an artifact.

### 中文摘要

- 新增安全、无硬件的 `common-vision --demo`。
- 运行数据迁移到统一应用数据目录，源码目录不再作为默认写入位置。
- 完成 Apache-2.0 开源发布、双语文档、CI、GitHub Release 与 PyPI 发布流程。

## 1.1.0 - 2026-08-04

### Algorithm quality and acceptance

- 统一网页、桌面端和离线链路的 ROI、Gamma、背景校正与 CLAHE 预处理语义。
- 标定增加采样多样性、重复姿态拒绝、异常视图剔除和 `quality_pass` 控制门。
- 钢球增加自适应圆精修、测量置信度、稳定 ID、遮挡保留、全局关联和 80 ms/50 Hz 控制边界。
- A4 瞄准增加靶框几何/对比度、时序突跳、激光置信度、输出斜率与锁定迟滞门控。
- 导航增加 Huber 鲁棒拟合、内点率、时序平滑和突变二次确认。
- QR/ArUco/AprilTag 平面位姿增加正深度、有限距离和重投影误差拒绝。
- 新增 `common-vision-eval` 真值评测与商业发布硬门禁；无真实标注时不再得出准确率结论。

## 1.0.0 - 2026-08-04

### Product runtime

- 新增统一商业化首页和 11 个模块的实时状态聚合。
- 新增环境变量/命令行统一配置、严格类型与边界校验。
- 默认监听地址改为 `127.0.0.1`；外网卡监听无认证时明确告警。
- 新增 Waitress 与 Gunicorn 单 worker 生产入口和统一资源关闭。
- 新增 `/healthz`、`/readyz`、版本、状态和请求指标接口。

### Security and operations

- 新增可选 Basic/Bearer 访问令牌、同源写操作校验和可信 Host 配置。
- 新增请求编号、结构化访问日志、统一 API 错误、上传限制和安全响应头。
- 移除云台页内联脚本，使全站可启用严格 CSP。
- 新增部署前诊断、systemd、Nginx TLS、安装、验收和干净发布流程。

### Compatibility

- 保留原有 Blueprint URL、视觉算法、串口协议、网页 API 和桌面入口。
- 完成现有自动化回归，硬件相关用例仍需目标设备验收。
