# 统一视频源管理页面

独立页面 `/video-source/` 为预处理、世界坐标、通用识别、车辆导航、钢球追踪和 A4 瞄准提供同一个最新帧源。默认仍使用现有 USB/CSI 摄像头；可在不改变各功能页 URL 和 API 的前提下切换到本地视频、RTSP、HTTP MJPEG 或 UDP 图传。

## 后端与运行要求

- USB 使用现有 OpenCV/V4L2 后端。
- CSI 使用现有 Picamera2 后端。
- 文件和网络流使用系统 `ffmpeg`、`ffprobe` 子进程；树莓派需要安装 FFmpeg。
- 网络解码器由独立监控线程管理，读取超时后终止旧进程，按指数退避重新探测和连接。
- 帧仓库只保存最新一帧；算法变慢时跳过旧帧，不建立延迟队列。

树莓派安装：

```bash
sudo apt update
sudo apt install -y ffmpeg
```

主入口默认启动方式不变：

```bash
python -B -m main_page.app --camera-backend opencv --host 0.0.0.0 --port 5000
```

也可以直接指定初始网络源：

```bash
python -B -m main_page.app \
  --camera-backend opencv \
  --video-source-type rtsp \
  --video-source-uri 'rtsp://user:password@camera/stream' \
  --video-rtsp-transport tcp \
  --host 0.0.0.0 --port 5000
```

## 文件与 UDP

本地视频和 RTP SDP 文件必须放在 `video_source_page/data/videos/` 下，避免页面读取项目外任意文件。配置档保存在 `video_source_page/profiles/*.json`，二者均由 `.gitignore` 排除。

UDP 支持：

- `mpegts`：MPEG-TS over UDP，例如 `udp://0.0.0.0:5600`。
- `h264`：裸 H264 字节流。
- `hevc`：裸 H265/HEVC 字节流。
- `rtp_sdp`：通过 `data/videos/` 中的 SDP 文件描述 RTP 编码和端口。

UDP 现场配置建议填写输出宽度和高度。显式尺寸会让唯一的 FFmpeg 解码进程直接监听端口，避免单播流的首个编码头被独立探测进程消费；未填写时会使用受连接超时限制的 FFprobe 自动探测。发送端也应在关键帧重复 SPS/PPS/VPS 等编码头。

## 帧与结果过期

每次成功连接都会增加 `source_generation`。切源或重连后，各消费者会重置光流、追踪 ID、导航状态或测量缓存，旧代次结果不得继续用于控制。

过期判断使用 `time.monotonic()`：

- 视频源页面默认 1000 ms 后标记画面过期。
- 钢球追踪与控制链默认严格按 80 ms 结果新鲜度门限处理；超时结果只用于诊断显示。
- A4 瞄准默认 200 ms，并向云台服务提交 `enable=false`。
- 通用识别和世界坐标默认 1000 ms。

状态 API 会返回 `freshness`、`result_stale`、帧年龄、实际 FPS、帧间隔、估算丢帧、应用主动丢帧、重连次数和连接代次。没有 RTP 序号或硬件帧号时，丢帧只能按时间间隔估算。

## 安全说明

- 状态 API 会隐藏 URL 用户名、密码和查询参数。
- 配置档可能包含原始网络凭据，仅写入设备本地且 Linux 下权限设为 `0600`；不要将配置档提交到 Git。
- 页面当前仍应只部署在可信网络；现有 Flask 控制 API 没有用户认证。
- 绝对端到端延迟需要发送端与树莓派时钟同步并携带采集时间戳；控制过期判断不依赖系统墙上时间。

## 测试

```bash
python -m pytest video_source_page/tests -q
```

测试覆盖配置校验与凭据脱敏、本地源租约、直播探测超时、UDP 单监听连接、网络源首次连接失败后的自动恢复、连接代次、页面 API 和配置档。
