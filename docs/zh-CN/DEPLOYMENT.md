# 生产部署手册（中文）

## 1. 目标架构

推荐在树莓派 5 或 Linux 工控机上使用单个应用进程、12 个 HTTP 线程。摄像头、视频源管理器和串口客户端由同一进程持有；Nginx 只负责 TLS、连接限制和反向代理。

```text
Browser / API client -> Nginx :443 -> Waitress or Gunicorn :5000
                                      |-- camera / FFmpeg
                                      |-- vision workers
                                      |-- /dev/serial0
                                      `-- runtime data
```

不能通过增加 Gunicorn worker 提升性能。算法并行应在应用内部完成；多 worker 会重复打开独占设备。

## 2. 树莓派准备

推荐 Raspberry Pi OS 64-bit Bookworm 或更新版本、Python 3.11+、主动散热和官方 5V/5A 电源。

```bash
sudo apt-get update
sudo apt-get install -y \
  python3 python3-venv python3-dev build-essential cmake ninja-build \
  ffmpeg v4l-utils libgl1 libglib2.0-0
```

检查设备：

```bash
v4l2-ctl --list-devices
ls -l /dev/serial0 /dev/video0
getent group video
getent group dialout
```

## 3. 自动安装

在发布包根目录执行：

```bash
sudo bash scripts/install_raspberry_pi.sh
```

脚本默认：

- 安装到 `/opt/common-vision/current`；
- 创建 `commonvision` 系统用户并加入 `video,dialout`；
- 创建 `/opt/common-vision/venv`；
- 安装生产依赖；
- 生成 `/etc/common-vision/common-vision.env` 和随机访问令牌；
- 安装并启动 `common-vision.service`。

可在执行前传入：

```bash
COMMON_VISION_INSTALL_ROOT=/srv/common-vision \
COMMON_VISION_SERVICE_USER=vision \
COMMON_VISION_SKIP_APT=1 \
sudo -E bash scripts/install_raspberry_pi.sh
```

## 4. 手动配置

环境文件权限应为 `root:commonvision 0640`。至少核对：

```dotenv
COMMON_VISION_HOST=127.0.0.1
COMMON_VISION_PORT=5000
COMMON_VISION_SERVER=waitress
COMMON_VISION_ACCESS_TOKEN=<随机令牌>
COMMON_VISION_CAMERA_BACKEND=opencv
COMMON_VISION_CAMERA_INDEX=0
COMMON_VISION_GIMBAL_PORT=/dev/serial0
```

若不使用 Nginx 且需要局域网直连，将 Host 改为 `0.0.0.0`。不要直接把端口暴露到互联网。

## 5. Nginx 与 TLS

复制 `deploy/nginx/common-vision.conf`，替换域名和证书路径。MJPEG 与长任务需要关闭代理缓冲并提高读取超时。

```bash
sudo nginx -t
sudo systemctl reload nginx
```

经域名访问时增加：

```dotenv
COMMON_VISION_TRUSTED_HOSTS=vision.example.com
COMMON_VISION_ALLOWED_ORIGINS=https://vision.example.com
COMMON_VISION_FORCE_HTTPS=true
```

## 6. 首次启动与验收

```bash
sudo -u commonvision /opt/common-vision/venv/bin/common-vision-doctor
sudo systemctl restart common-vision.service
sudo systemctl status common-vision.service --no-pager
journalctl -u common-vision.service -n 100 --no-pager
curl -fsS http://127.0.0.1:5000/healthz
curl -fsS http://127.0.0.1:5000/readyz
```

然后按 [ACCEPTANCE.md](ACCEPTANCE.md) 完成相机、模型、坐标、串口、急停、录像和断电恢复实测。

## 7. 数据备份

升级前停止服务并备份以下设备数据：

- `camera_calibration_page/data/` 与 `outputs/`；
- `world_measurement_page/profiles/`；
- `aiming_target_page/config/`；
- `ball_tracking_page/models/`；
- `target_recognition_page/models/` 与 `reference_templates/`；
- `video_source_page/profiles/`；
- `record_replay_page/data/`。

```bash
sudo systemctl stop common-vision.service
sudo tar -C /opt/common-vision/current -czf /var/backups/common-vision-device-data.tgz \
  camera_calibration_page/data camera_calibration_page/outputs \
  world_measurement_page/profiles aiming_target_page/config \
  ball_tracking_page/models target_recognition_page/models \
  target_recognition_page/reference_templates video_source_page/profiles \
  record_replay_page/data
sudo systemctl start common-vision.service
```

定期执行恢复演练；只有实际解压并通过校验的备份才算有效。

## 8. 升级与回滚

1. 备份设备数据和当前环境文件。
2. 在新目录解压发布包并创建新虚拟环境或升级依赖。
3. 合并设备数据，不覆盖新版本代码。
4. 运行 Doctor、全量测试和合成模式烟雾测试。
5. 原子切换 `current` 软链接并重启服务。
6. 观察日志、相机帧率、算法延迟和串口心跳至少一个任务周期。

回滚时把 `current` 指回上一版本并恢复与其匹配的配置快照。数据库或配置 schema 发生升级时必须使用对应版本的迁移说明。

## 9. 运维指标

- `/healthz`：进程存活。
- `/readyz`：进程尚未进入关闭阶段且服务注册完成。
- `/api/system/status`：模块状态、运行数、错误摘要和请求指标。
- `/api/system/metrics`：请求总数、5xx、在途请求、平均耗时和进程运行时间。

告警至少覆盖：服务反复重启、5xx 增长、相机读失败、断流重连、结果年龄过大、串口心跳超时、急停激活、磁盘空间不足和 CPU 降频。
