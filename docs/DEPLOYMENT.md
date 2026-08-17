# Deployment

[简体中文](zh-CN/DEPLOYMENT.md)

Use one application process because cameras and serial ports are exclusive. Nginx
terminates TLS; Waitress or a single Gunicorn worker serves the application.

## Raspberry Pi installer

From a verified release archive:

```bash
sudo bash scripts/install_raspberry_pi.sh
```

The installer creates a system user, virtual environment, versioned release,
`/var/lib/common-vision` data root, random access token, and systemd service.

## Manual service

```bash
python -m venv /opt/common-vision/venv
/opt/common-vision/venv/bin/pip install "common-vision-studio[production]"
export COMMON_VISION_DATA_DIR=/var/lib/common-vision
export COMMON_VISION_ACCESS_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
common-vision --host 127.0.0.1 --server waitress --camera-backend opencv
```

Run `common-vision-doctor --strict`, protect the data directory, configure TLS and
trusted hosts, and complete physical acceptance before enabling control outputs.
Back up the data directory independently from the Python environment and release
files.
