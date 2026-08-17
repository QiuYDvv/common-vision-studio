#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "${EUID}" -ne 0 ]]; then
    echo "请使用 sudo 运行此脚本。" >&2
    exit 2
fi

SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_ROOT="${COMMON_VISION_INSTALL_ROOT:-/opt/common-vision}"
SERVICE_USER="${COMMON_VISION_SERVICE_USER:-commonvision}"
SKIP_APT="${COMMON_VISION_SKIP_APT:-0}"
SKIP_START="${COMMON_VISION_SKIP_START:-0}"
ALLOW_UPGRADE="${COMMON_VISION_ALLOW_UPGRADE:-0}"
RELEASE_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RELEASE_DIR="${INSTALL_ROOT}/releases/${RELEASE_ID}"
VENV_DIR="${INSTALL_ROOT}/venv"
DATA_ROOT="${COMMON_VISION_DATA_DIR:-/var/lib/common-vision}"
CONFIG_DIR="/etc/common-vision"
ENV_FILE="${CONFIG_DIR}/common-vision.env"
SERVICE_FILE="/etc/systemd/system/common-vision.service"

if [[ -e "${INSTALL_ROOT}/current" && "${ALLOW_UPGRADE}" != "1" ]]; then
    echo "检测到已有安装。升级前请备份设备数据，再设置 COMMON_VISION_ALLOW_UPGRADE=1。" >&2
    exit 3
fi

if [[ "${SKIP_APT}" != "1" ]]; then
    apt-get update
    apt-get install -y \
        python3 python3-venv python3-dev build-essential cmake ninja-build \
        ffmpeg v4l-utils libgl1 libglib2.0-0 rsync
fi

if ! getent group "${SERVICE_USER}" >/dev/null; then
    groupadd --system "${SERVICE_USER}"
fi
if ! id "${SERVICE_USER}" >/dev/null 2>&1; then
    useradd --system --gid "${SERVICE_USER}" --home-dir "${INSTALL_ROOT}" --shell /usr/sbin/nologin "${SERVICE_USER}"
fi
for group in video dialout; do
    if getent group "${group}" >/dev/null; then
        usermod -a -G "${group}" "${SERVICE_USER}"
    fi
done

install -d -o "${SERVICE_USER}" -g "${SERVICE_USER}" -m 0750 \
    "${INSTALL_ROOT}/releases" "${RELEASE_DIR}" "${DATA_ROOT}"
rsync -a --delete \
    --exclude '.git/' --exclude '.env' --exclude '.venv*/' --exclude '.vscode/' \
    --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.ruff_cache/' \
    --exclude 'dist/' --exclude 'build/' --exclude '*.pyc' --exclude '*.log' \
    --exclude 'ball_tracking_page/cpp/build/' \
    "${SOURCE_DIR}/" "${RELEASE_DIR}/"

if [[ -L "${INSTALL_ROOT}/current" && "${ALLOW_UPGRADE}" == "1" ]]; then
    OLD_RELEASE="$(readlink -f "${INSTALL_ROOT}/current")"
    for relative in \
        camera_calibration_page/data camera_calibration_page/outputs \
        camera_capture_page/data world_measurement_page/profiles \
        aiming_target_page/config ball_tracking_page/models \
        target_recognition_page/models target_recognition_page/reference_templates \
        video_source_page/profiles record_replay_page/data; do
        if [[ -e "${OLD_RELEASE}/${relative}" ]]; then
            install -d "${DATA_ROOT}/${relative}"
            rsync -a --ignore-existing "${OLD_RELEASE}/${relative}/" "${DATA_ROOT}/${relative}/"
        fi
    done
fi

chown -R "${SERVICE_USER}:${SERVICE_USER}" "${RELEASE_DIR}"
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${DATA_ROOT}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python3 -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
"${VENV_DIR}/bin/python" -m pip install "${RELEASE_DIR}[production]"

install -d -o root -g "${SERVICE_USER}" -m 0750 "${CONFIG_DIR}"
if [[ ! -f "${ENV_FILE}" ]]; then
    ACCESS_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
    umask 0077
    {
        echo "COMMON_VISION_ENV=production"
        echo "COMMON_VISION_HOST=0.0.0.0"
        echo "COMMON_VISION_PORT=5000"
        echo "COMMON_VISION_SERVER=waitress"
        echo "COMMON_VISION_DATA_DIR=${DATA_ROOT}"
        echo "COMMON_VISION_ACCESS_USERNAME=admin"
        echo "COMMON_VISION_ACCESS_TOKEN=${ACCESS_TOKEN}"
        echo "COMMON_VISION_CAMERA_BACKEND=opencv"
        echo "COMMON_VISION_GIMBAL_PORT=/dev/serial0"
        echo "COMMON_VISION_LOG_FORMAT=json"
        echo "OMP_NUM_THREADS=2"
        echo "OPENBLAS_NUM_THREADS=2"
    } > "${ENV_FILE}"
    chown root:"${SERVICE_USER}" "${ENV_FILE}"
    chmod 0640 "${ENV_FILE}"
    echo "已生成访问令牌，保存在 ${ENV_FILE}。请通过受控渠道交付，不要写入工单或聊天记录。"
fi

ln -sfn "${RELEASE_DIR}" "${INSTALL_ROOT}/current.new"
mv -Tf "${INSTALL_ROOT}/current.new" "${INSTALL_ROOT}/current"

sed \
    -e "s|User=commonvision|User=${SERVICE_USER}|" \
    -e "s|Group=commonvision|Group=${SERVICE_USER}|" \
    -e "s|WorkingDirectory=/opt/common-vision/current|WorkingDirectory=${INSTALL_ROOT}/current|" \
    -e "s|/opt/common-vision/venv|${VENV_DIR}|g" \
    -e "s|/var/lib/common-vision|${DATA_ROOT}|g" \
    "${RELEASE_DIR}/deploy/systemd/common-vision.service" > "${SERVICE_FILE}"
chmod 0644 "${SERVICE_FILE}"

systemctl daemon-reload
systemctl enable common-vision.service
if [[ "${SKIP_START}" != "1" ]]; then
    systemctl restart common-vision.service
    systemctl --no-pager --full status common-vision.service
fi

echo "安装完成：${RELEASE_DIR}"
