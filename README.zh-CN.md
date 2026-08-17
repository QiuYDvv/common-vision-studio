# Common Vision Studio

[English](README.md) | 简体中文

面向树莓派和 Linux 边缘设备的开源视觉工作台：在一个浏览器中完成相机标定、
OpenCV/YOLO 流水线、世界坐标测量、云台控制以及可复现的任务回放。

![Common Vision Studio 模拟演示](docs/assets/demo.gif)

> 仓库中的媒体均由安全模拟模式生成，不代表真实硬件或模型性能。

## 为什么使用它

- 多个算法共享一个最新帧视频源，避免重复打开摄像头；
- 统一相机标定、预处理、识别、世界坐标与任务流水线；
- 云台协议具备心跳、过期失效、急停和激光显式授权边界；
- 支持录像、事件、配置快照、离线回放、A/B 对比和真值评测；
- 无摄像头、串口或模型也能安全启动演示。

## 三分钟演示

需要 Python 3.11 或更高版本：

```bash
python -m pip install common-vision-studio
common-vision --demo
```

打开 <http://127.0.0.1:5000>。Demo 固定监听本机回环地址，使用合成画面和
进程内模拟云台，关闭激光授权，并把运行数据保存在隔离的临时目录。

从源码开发：

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
common-vision --demo
```

## 核心能力

| 领域 | 能力 |
| --- | --- |
| 采集 | OpenCV/Picamera2、文件、RTSP、MJPEG、UDP、断流重连 |
| 标定 | 多样性采样、异常视图剔除、去畸变和质量门控 |
| 视觉 | ROI、光照校正、颜色/形状/字符/二维码/标志/YOLO 识别 |
| 几何 | 相机与世界坐标、单应性、位姿和已知尺寸测距 |
| 任务 | 车辆导航、钢球追踪、A4 靶纸规划与瞄准 |
| 控制 | 串口帧、心跳、遥测、指令过期、急停和激光授权 |
| 复现 | 录制、回放、配置包、评分与真值评测 |

## 架构

```mermaid
flowchart LR
  Sources[相机 / 文件 / 网络流 / 模拟] --> Hub[共享最新帧中心]
  Hub --> Vision[标定与视觉服务]
  Vision --> Tasks[测量与任务流水线]
  Tasks --> Safety[过期、授权与急停]
  Safety --> Gimbal[云台协议 / 模拟传输]
  Hub --> Sessions[录制、回放与评测]
  Vision --> Sessions
```

## 安装组合

```bash
pip install common-vision-studio                 # 核心与安全演示
pip install "common-vision-studio[production]"  # Waitress/Gunicorn
pip install "common-vision-studio[inference]"   # Ultralytics 与 NCNN
```

运行数据默认存放在操作系统应用数据目录，也可通过 `--data-dir PATH` 或
`COMMON_VISION_DATA_DIR` 指定。真实部署前请运行 `common-vision-doctor`。

## 文档

- [快速开始](docs/zh-CN/GETTING_STARTED.md)
- [架构说明](docs/zh-CN/ARCHITECTURE.md)
- [硬件兼容](docs/zh-CN/HARDWARE_COMPATIBILITY.md)
- [生产部署](docs/zh-CN/DEPLOYMENT.md)
- [运维 API](docs/zh-CN/API.md)
- [算法验证](docs/zh-CN/ALGORITHM_VALIDATION.md)
- [维护者发布指南](docs/zh-CN/MAINTAINER_RELEASE.md)
- [项目路线图](ROADMAP.md)

欢迎提交 Issue 和 Pull Request，请先阅读 [贡献指南](CONTRIBUTING.md)。安全问题
请按 [SECURITY.md](SECURITY.md) 私密报告。代码采用 [Apache-2.0](LICENSE)，
模型与数据授权边界见 [MODEL_LICENSES.md](MODEL_LICENSES.md)。
