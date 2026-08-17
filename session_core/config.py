"""统一配置注册表、不可变任务预设和安全导入导出。"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import platform
import re
import shutil
import sys
import threading
import time
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import cv2

from .events import config_revision

LOGGER = logging.getLogger(__name__)

PRESET_PART = re.compile(r"^[0-9A-Za-z_-]{1,96}$")


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    ascii_value = re.sub(r"[^0-9A-Za-z_-]+", "-", value.strip()).strip("-")
    return ascii_value[:64] or "preset"


@dataclass(slots=True)
class ConfigComponent:
    name: str
    export: Callable[[], dict[str, Any]]
    validate: Callable[[dict[str, Any]], None]
    apply: Callable[[dict[str, Any]], Any]
    health: Callable[[], dict[str, Any]] | None = None


@dataclass(frozen=True, slots=True)
class AssetBinding:
    key: str
    path: Path
    include_in_light: bool = True
    optional: bool = True


class ConfigRegistry:
    """跨页面捕获和原子应用配置；失败时按反向顺序回滚。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._components: dict[str, ConfigComponent] = {}
        self._assets: dict[str, AssetBinding] = {}
        self._asset_hash_cache: dict[Path, tuple[int, int, int, str]] = {}

    def register(self, component: ConfigComponent) -> None:
        if not PRESET_PART.fullmatch(component.name):
            raise ValueError(f"配置组件名称无效：{component.name}")
        with self._lock:
            if component.name in self._components:
                raise ValueError(f"配置组件已注册：{component.name}")
            self._components[component.name] = component

    def register_asset(
        self,
        key: str,
        path: str | Path,
        *,
        include_in_light: bool = True,
        optional: bool = True,
    ) -> None:
        if not PRESET_PART.fullmatch(key):
            raise ValueError(f"资源名称无效：{key}")
        binding = AssetBinding(key, Path(path).resolve(), include_in_light, optional)
        with self._lock:
            self._assets[key] = binding

    def component_names(self) -> list[str]:
        with self._lock:
            return sorted(self._components)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            components = {
                name: component.export() for name, component in self._components.items()
            }
            assets = {key: self._asset_status(binding) for key, binding in self._assets.items()}
        snapshot = {
            "schema_version": 1,
            "created_wall_time_ns": time.time_ns(),
            "software": {
                "python": sys.version.split()[0],
                "opencv": cv2.__version__,
                "platform": platform.platform(),
                "machine": platform.machine(),
            },
            "components": components,
            "assets": assets,
        }
        snapshot["config_revision"] = config_revision(components)
        return snapshot

    def _asset_status(self, binding: AssetBinding) -> dict[str, Any]:
        path = binding.path
        if not path.exists():
            return {
                "available": False,
                "path": str(path),
                "kind": "directory" if path.suffix == "" else "file",
                "files": [],
            }
        files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
        rows = []
        for item in files:
            relative = item.name if path.is_file() else item.relative_to(path).as_posix()
            stat = item.stat()
            cached = self._asset_hash_cache.get(item)
            signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if cached is not None and cached[:3] == signature:
                digest = cached[3]
            else:
                digest = _sha256(item)
                self._asset_hash_cache[item] = (*signature, digest)
            rows.append({"path": relative, "size_bytes": stat.st_size, "sha256": digest})
        return {
            "available": True,
            "path": str(path),
            "kind": "file" if path.is_file() else "directory",
            "files": rows,
        }

    def validate_snapshot(self, snapshot: dict[str, Any]) -> None:
        if not isinstance(snapshot, dict) or snapshot.get("schema_version") != 1:
            raise ValueError("不支持的配置快照版本")
        values = snapshot.get("components")
        if not isinstance(values, dict):
            raise ValueError("配置快照缺少 components")
        with self._lock:
            for name, config in values.items():
                component = self._components.get(name)
                if component is None:
                    raise ValueError(f"当前程序不支持配置组件：{name}")
                if not isinstance(config, dict):
                    raise ValueError(f"组件 {name} 的配置必须是对象")
                component.validate(config)

    def apply_snapshot(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        self.validate_snapshot(snapshot)
        values = snapshot["components"]
        with self._lock:
            before = {name: self._components[name].export() for name in values}
            applied: list[str] = []
            try:
                for name, config in values.items():
                    self._components[name].apply(config)
                    applied.append(name)
                health: dict[str, Any] = {}
                for name in values:
                    callback = self._components[name].health
                    if callback is not None:
                        state = callback()
                        health[name] = state
                        if state.get("ok") is False:
                            raise RuntimeError(f"组件 {name} 健康检查失败：{state}")
            except Exception:
                for name in reversed(applied):
                    try:
                        self._components[name].apply(before[name])
                    except Exception:
                        LOGGER.exception("configuration_rollback_failed component=%s", name)
                        continue
                raise
        current = self.snapshot()
        return {
            "applied": list(values),
            "config_revision": current["config_revision"],
            "health": health,
        }

    def collect_assets(self, destination: Path, *, full: bool) -> list[dict[str, Any]]:
        destination.mkdir(parents=True, exist_ok=True)
        manifest: list[dict[str, Any]] = []
        with self._lock:
            bindings = tuple(self._assets.values())
        for binding in bindings:
            if not full and not binding.include_in_light:
                continue
            source = binding.path
            if not source.exists():
                if binding.optional:
                    continue
                raise FileNotFoundError(f"配置资源不存在：{source}")
            target_root = destination / binding.key
            if source.is_file():
                target_root.mkdir(parents=True, exist_ok=True)
                target = target_root / source.name
                shutil.copy2(source, target)
                files = [(source.name, target)]
                kind = "file"
            else:
                shutil.copytree(source, target_root, dirs_exist_ok=True)
                files = [
                    (item.relative_to(target_root).as_posix(), item)
                    for item in sorted(target_root.rglob("*")) if item.is_file()
                ]
                kind = "directory"
            for relative, target in files:
                manifest.append({
                    "key": binding.key,
                    "kind": kind,
                    "path": f"assets/{binding.key}/{relative}",
                    "relative_path": relative,
                    "size_bytes": target.stat().st_size,
                    "sha256": _sha256(target),
                })
        return manifest

    def asset_bindings(self) -> dict[str, AssetBinding]:
        with self._lock:
            return dict(self._assets)


class _AssetTransaction:
    def __init__(self, registry: ConfigRegistry, preset_dir: Path, rows: list[dict[str, Any]]) -> None:
        self.registry = registry
        self.preset_dir = preset_dir
        self.rows = rows
        self.operations: list[tuple[Path, Path | None]] = []

    def apply(self) -> None:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in self.rows:
            grouped.setdefault(str(row["key"]), []).append(row)
        bindings = self.registry.asset_bindings()
        for key, entries in grouped.items():
            binding = bindings.get(key)
            if binding is None:
                raise ValueError(f"当前程序不支持配置资源：{key}")
            destination = binding.path
            temporary = destination.parent / f".{destination.name}.import_{uuid.uuid4().hex}"
            backup: Path | None = None
            kind = entries[0].get("kind")
            if kind == "file":
                temporary.parent.mkdir(parents=True, exist_ok=True)
                source = self.preset_dir / entries[0]["path"]
                shutil.copy2(source, temporary)
            else:
                temporary.mkdir(parents=True)
                for row in entries:
                    source = self.preset_dir / row["path"]
                    target = temporary.joinpath(*PurePosixPath(row["relative_path"]).parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
            if destination.exists():
                backup = destination.parent / f".{destination.name}.backup_{uuid.uuid4().hex}"
                destination.replace(backup)
            self.operations.append((destination, backup))
            try:
                temporary.replace(destination)
            except Exception:
                self.rollback()
                if temporary.exists():
                    if temporary.is_dir():
                        shutil.rmtree(temporary)
                    else:
                        temporary.unlink()
                raise

    def commit(self) -> None:
        for _, backup in self.operations:
            if backup is None or not backup.exists():
                continue
            if backup.is_dir():
                shutil.rmtree(backup)
            else:
                backup.unlink()
        self.operations.clear()

    def rollback(self) -> None:
        for destination, backup in reversed(self.operations):
            if destination.exists():
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink()
            if backup is not None and backup.exists():
                backup.replace(destination)
        self.operations.clear()


class PresetStore:
    def __init__(self, root: str | Path, registry: ConfigRegistry) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry = registry
        self._lock = threading.RLock()
        self._pointers_path = self.root / "pointers.json"

    def _preset_path(self, preset_id: str) -> Path:
        parts = str(preset_id).split("/")
        if len(parts) != 2 or not all(PRESET_PART.fullmatch(part) for part in parts):
            raise ValueError("预设 ID 无效")
        path = (self.root / parts[0] / parts[1]).resolve()
        if self.root not in path.parents:
            raise ValueError("预设路径越界")
        return path

    def save(
        self,
        name: str,
        *,
        notes: str = "",
        full: bool = False,
        snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        name = str(name).strip()
        if not name:
            raise ValueError("预设名称不能为空")
        slug = _slug(name)
        revision = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        preset_id = f"{slug}/{revision}"
        path = self._preset_path(preset_id)
        path.mkdir(parents=True)
        snapshot = snapshot or self.registry.snapshot()
        self.registry.validate_snapshot(snapshot)
        asset_rows = self.registry.collect_assets(path / "assets", full=full)
        document = {
            "schema_version": 1,
            "preset_id": preset_id,
            "name": name,
            "revision": revision,
            "created_wall_time_ns": time.time_ns(),
            "notes": str(notes),
            "full_bundle": bool(full),
            "snapshot": snapshot,
            "assets": asset_rows,
        }
        _atomic_json(path / "preset.json", document)
        return self._summary(document)

    @staticmethod
    def _summary(document: dict[str, Any]) -> dict[str, Any]:
        snapshot = document.get("snapshot", {})
        return {
            "preset_id": document.get("preset_id"),
            "name": document.get("name"),
            "revision": document.get("revision"),
            "created_wall_time_ns": document.get("created_wall_time_ns"),
            "notes": document.get("notes", ""),
            "full_bundle": bool(document.get("full_bundle", False)),
            "config_revision": snapshot.get("config_revision"),
            "asset_count": len(document.get("assets", [])),
        }

    def load(self, preset_id: str) -> dict[str, Any]:
        path = self._preset_path(preset_id) / "preset.json"
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError("预设不存在") from exc
        if document.get("schema_version") != 1:
            raise ValueError("不支持的预设版本")
        return document

    def list(self) -> list[dict[str, Any]]:
        pointers = self.pointers()
        rows: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*/*/preset.json"), reverse=True):
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            summary = self._summary(document)
            summary["last_valid"] = pointers.get("last_valid") == summary["preset_id"]
            summary["last_confirmed"] = pointers.get("last_confirmed") == summary["preset_id"]
            rows.append(summary)
        return rows

    def delete(self, preset_id: str) -> dict[str, Any]:
        """Delete a preset and clear pointers that referenced it."""
        with self._lock:
            path = self._preset_path(preset_id)
            self.load(preset_id)
            if not path.is_dir():
                raise ValueError("预设路径无效")
            shutil.rmtree(path)
            pointers = self.pointers()
            changed = False
            for key in ("last_valid", "last_confirmed"):
                if pointers.get(key) == preset_id:
                    pointers[key] = None
                    changed = True
            if changed:
                _atomic_json(self._pointers_path, pointers)
            return {"deleted": str(preset_id), "pointers": pointers}

    def _validate_assets(self, path: Path, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            key = str(row.get("key", ""))
            kind = str(row.get("kind", ""))
            raw_path = str(row.get("path", ""))
            raw_relative = str(row.get("relative_path", ""))
            relative = PurePosixPath(raw_path)
            asset_relative = PurePosixPath(raw_relative)
            if (
                not PRESET_PART.fullmatch(key)
                or kind not in {"file", "directory"}
                or not raw_path
                or not raw_relative
                or "\\" in raw_path
                or "\\" in raw_relative
                or relative.is_absolute()
                or asset_relative.is_absolute()
                or not asset_relative.parts
                or ".." in relative.parts
                or ".." in asset_relative.parts
                or relative.parts[:2] != ("assets", key)
            ):
                raise ValueError("预设资源路径越界")
            source = path.joinpath(*relative.parts).resolve()
            if path.resolve() not in source.parents:
                raise ValueError("预设资源路径越界")
            if not source.is_file():
                raise ValueError(f"预设资源缺失：{relative}")
            if source.stat().st_size != int(row.get("size_bytes", -1)) or _sha256(source) != row.get("sha256"):
                raise ValueError(f"预设资源校验失败：{relative}")

    def apply(self, preset_id: str) -> dict[str, Any]:
        with self._lock:
            document = self.load(preset_id)
            path = self._preset_path(preset_id)
            rows = document.get("assets", [])
            if not isinstance(rows, list):
                raise ValueError("预设资源清单无效")
            self._validate_assets(path, rows)
            snapshot = document.get("snapshot")
            self.registry.validate_snapshot(snapshot)
            assets = _AssetTransaction(self.registry, path, rows)
            try:
                assets.apply()
                result = self.registry.apply_snapshot(snapshot)
            except Exception:
                assets.rollback()
                raise
            assets.commit()
            self.mark(preset_id, "last_valid")
            return {"preset": self._summary(document), **result}

    def pointers(self) -> dict[str, str | None]:
        try:
            value = json.loads(self._pointers_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            value = {}
        return {
            "last_valid": value.get("last_valid"),
            "last_confirmed": value.get("last_confirmed"),
        }

    def mark(self, preset_id: str, pointer: str) -> dict[str, str | None]:
        if pointer not in {"last_valid", "last_confirmed"}:
            raise ValueError("未知成功参数类型")
        self.load(preset_id)
        value = self.pointers()
        value[pointer] = preset_id
        _atomic_json(self._pointers_path, value)
        return value

    def export_bundle(self, preset_id: str) -> bytes:
        path = self._preset_path(preset_id)
        self.load(preset_id)
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for item in sorted(path.rglob("*")):
                if item.is_file():
                    archive.write(item, item.relative_to(path).as_posix())
        return output.getvalue()

    def import_bundle(self, data: bytes) -> dict[str, Any]:
        if not data:
            raise ValueError("导入文件为空")
        if len(data) > 512 * 1024 * 1024:
            raise ValueError("配置包不能超过 512 MiB")
        temporary = self.root / f".import_{uuid.uuid4().hex}"
        temporary.mkdir()
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as archive:
                if len(archive.infolist()) > 10000:
                    raise ValueError("配置包文件数量过多")
                unpacked_size = sum(info.file_size for info in archive.infolist())
                if unpacked_size > 1024 * 1024 * 1024:
                    raise ValueError("配置包解压后不能超过 1 GiB")
                for info in archive.infolist():
                    raw_name = info.filename
                    relative = PurePosixPath(raw_name)
                    if (
                        not raw_name
                        or "\\" in raw_name
                        or relative.is_absolute()
                        or ".." in relative.parts
                    ):
                        raise ValueError("配置包包含越界路径")
                    if info.is_dir():
                        continue
                    target = temporary.joinpath(*relative.parts).resolve()
                    if temporary.resolve() not in target.parents:
                        raise ValueError("配置包包含越界路径")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info, "r") as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
            document_path = temporary / "preset.json"
            document = json.loads(document_path.read_text(encoding="utf-8"))
            if document.get("schema_version") != 1:
                raise ValueError("不支持的配置包版本")
            self.registry.validate_snapshot(document.get("snapshot"))
            asset_rows = document.get("assets", [])
            if not isinstance(asset_rows, list) or any(not isinstance(row, dict) for row in asset_rows):
                raise ValueError("配置包资源清单无效")
            self._validate_assets(temporary, asset_rows)
            name = str(document.get("name") or "imported")
            slug = _slug(name)
            revision = f"import_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
            preset_id = f"{slug}/{revision}"
            document["preset_id"] = preset_id
            document["revision"] = revision
            document["imported_wall_time_ns"] = time.time_ns()
            _atomic_json(document_path, document)
            destination = self._preset_path(preset_id)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary.replace(destination)
            return self._summary(document)
        except Exception:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise
