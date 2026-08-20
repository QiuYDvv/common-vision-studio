# Getting started

[简体中文](zh-CN/GETTING_STARTED.md)

## Safe demo

Install Python 3.11 or newer, then run:

```bash
python -m pip install --upgrade pip
python -m pip install common-vision-studio
common-vision --demo
```

Open <http://127.0.0.1:5000>. Demo mode overrides camera, stream, model, server,
host, and serial settings. It uses synthetic frames, an in-process gimbal transport,
laser authorization off, and an isolated temporary data directory.

## Development checkout

```bash
git clone https://github.com/QiuYDvv/common-vision-studio.git
cd common-vision-studio
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
python -m pytest -q
common-vision --demo
```

## Real devices

Install the production extra and select a persistent data directory:

```bash
python -m pip install "common-vision-studio[production]"
common-vision-doctor
common-vision --data-dir /srv/common-vision-data --camera-backend opencv
```

On Windows, OpenCV is selected as the default camera backend. A local USB-camera
smoke test can therefore use:

```powershell
common-vision-doctor
common-vision --camera-index 0
```

Raspberry Pi CSI cameras should select `--camera-backend picamera2` explicitly.

Do not expose the service outside loopback without an access token and TLS proxy.
Real motors, gimbals, and lasers require physical isolation, a hardware E-stop, and
the acceptance procedure documented in `zh-CN/ACCEPTANCE.md`.

## Data migration

Relative calibration, model, profile, and recording paths resolve below the data
root. Existing source-tree data is never moved automatically. To retain the old
layout temporarily, set `COMMON_VISION_DATA_DIR` to the former project root, then
copy the data into the new application data directory reported by
`common-vision-doctor`.
