# Hardware compatibility

[简体中文](zh-CN/HARDWARE_COMPATIBILITY.md)

| Component | Maintained path | Validation required |
| --- | --- | --- |
| Raspberry Pi 5 / 64-bit Raspberry Pi OS | Picamera2 or OpenCV, systemd, Nginx | Camera FPS, thermals, reconnects, permissions |
| Linux x86-64 industrial PC | OpenCV, V4L2, FFmpeg, Gunicorn/Waitress | Camera and serial device identifiers |
| Windows 11 | OpenCV, COM serial, Waitress | Camera backend, COM port, service wrapper |
| USB UVC camera | OpenCV | Resolution, FPS, exposure and unplug/reconnect |
| RTSP/MJPEG/UDP/file | FFmpeg | Timeout, reconnect, latency and credentials redaction |
| Custom gimbal controller | Included protocol and C codec | Golden frames, CRC faults, heartbeat, E-stop and power recovery |

"Supported" means the software path is maintained; it never means a particular
camera, motor, laser, model, or mechanical installation is safe without target
hardware validation. Open a hardware-compatibility issue with the redacted doctor
report, OS, Python version, camera/serial identifiers, resolution, FPS, and logs.
