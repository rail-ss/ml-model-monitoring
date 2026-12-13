"""Перенос строки LF в файлах результатов и в Windows: перевод строки в выборках, сценариях
и JSON-отчётах не зависит от ОС, поэтому SHA-256 детерминированных выборок совпадают.

pandas по умолчанию пишет CSV с os.linesep, а текстовый режим Python в Windows переводит
\\n в \\r\\n. В Linux подмена os.linesep воспроизводит поведение pandas в Windows; запись
JSON проверяется по фактическим байтам — в Windows этот тест проверяет перевод строк.
"""

import os

import pandas as pd
import pytest

from src import artifacts, config, data, generate_drift


@pytest.fixture
def windows_linesep(monkeypatch):
    monkeypatch.setattr(os, "linesep", "\r\n")


def test_pandas_default_follows_os_linesep(tmp_path, windows_linesep):
    """Контроль: без явного lineterminator подмена действует и CSV получает \\r\\n."""
    pd.DataFrame({"a": [1, 2]}).to_csv(tmp_path / "default.csv", index=False)
    assert b"\r\n" in (tmp_path / "default.csv").read_bytes()


def test_splits_are_written_with_lf(tmp_path, windows_linesep):
    frame = pd.DataFrame(0, index=range(3), columns=config.PROCESSED_COLUMNS)
    paths = data.save_splits({"train": frame}, tmp_path)
    content = paths["train"].read_bytes()
    assert b"\r" not in content and content.count(b"\n") == 4


def test_drift_scenarios_are_written_with_lf(drift_inputs, windows_linesep):
    root = drift_inputs
    assert generate_drift.main(["--processed-dir", str(root / "processed"),
                                "--models-dir", str(root / "models"),
                                "--output-dir", str(root / "out"),
                                "--reports-dir", str(root / "reports")]) == 0
    files = sorted((root / "out").rglob("*.csv"))
    assert files
    assert all(b"\r" not in path.read_bytes() for path in files)


def test_json_is_written_with_lf(tmp_path):
    artifacts.write_json(tmp_path / "report.json", {"значение": [1, 2]})
    content = (tmp_path / "report.json").read_bytes()
    assert b"\r" not in content and content.endswith(b"}\n")
