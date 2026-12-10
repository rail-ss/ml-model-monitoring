"""Запись и чтение JSON-артефактов, контрольные суммы и версии окружения."""

import hashlib
import json
import math
import platform
from importlib import metadata
from pathlib import Path

import numpy as np

KEY_PACKAGES = ["catboost", "scikit-learn", "pandas", "numpy", "xlrd"]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_jsonable(value):
    """Приводит numpy- и pandas-значения к стандартным типам JSON."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"Значение {value} нельзя сохранить в JSON")
        return value
    if isinstance(value, Path):
        return value.as_posix()
    return value


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_jsonable(data), ensure_ascii=False, indent=2, allow_nan=False)
    # Перенос строки LF и в Windows: файлы результатов совпадают побайтно на разных ОС.
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def _reject_constant(name):
    raise ValueError(f"недопустимая константа JSON {name}")


def read_json(path, strict=False):
    """Читает JSON; при strict=True отклоняет NaN, Infinity и -Infinity."""
    text = Path(path).read_text(encoding="utf-8")
    if strict:
        return json.loads(text, parse_constant=_reject_constant)
    return json.loads(text)


def environment_versions():
    versions = {"python": platform.python_version()}
    for package in KEY_PACKAGES:
        versions[package] = metadata.version(package)
    return versions


def relative_path(path, root):
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()
