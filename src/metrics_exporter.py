"""Экспортёр метрик качества модели для Prometheus: python -m src.metrics_exporter.

Публикует через /metrics три Gauge:

- ml_model_f1_score{scenario, intensity} — F1 класса 1 активного сценария;
- ml_model_f1_reference — F1 на Reference;
- ml_model_f1_threshold — порог алерта config.F1_ALERT_THRESHOLD.

F1 рассчитывается по прогнозам сохранённой модели CatBoost при пороге из её
метаданных и известным меткам подготовленной выборки. Активный сценарий задаётся
локальным файлом config.ACTIVE_SCENARIO_FILE ({"scenario": "S3", "intensity_percent": 50}),
который читается при каждом сборе метрик; HTTP-интерфейса управления нет.

Пути и SHA-256 выборок берутся из отчётов src.generate_drift (S0–S3) и
src.quality_experiment (уровни интенсивности S3). Инференс выполняется заново только
при изменении сценария или входных файлов; при ошибке F1 не публикуется вовсе —
прежнее значение не выдаётся за актуальное и не заменяется нулём.
"""

import argparse
import json
import logging
import os
import signal
import sys
import tempfile
import threading
from pathlib import Path

from prometheus_client import CollectorRegistry, start_http_server
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector
from sklearn.metrics import f1_score

from src import config
from src.artifacts import read_json, sha256_file
from src.data import load_split
from src.drift import DriftParameterError, rate_percent, validate_rate
from src.modeling import load_model

SCORE_METRIC = "ml_model_f1_score"
REFERENCE_METRIC = "ml_model_f1_reference"
THRESHOLD_METRIC = "ml_model_f1_threshold"
SCORE_LABELS = ("scenario", "intensity")
QUALITY_REPORT = "quality_experiment.json"

logger = logging.getLogger("metrics_exporter")


class ScenarioError(ValueError):
    """Активный сценарий задан неверно или его входные данные недоступны."""


def _resolve(path_text):
    path = Path(path_text)
    return path if path.is_absolute() else config.PROJECT_ROOT / path


# --- Файл активного сценария ----------------------------------------------------------------


def parse_scenario(data):
    """Проверяет описание сценария: {"scenario": ..., "intensity_percent": ...}."""
    if not isinstance(data, dict):
        raise ScenarioError("Описание сценария должно быть объектом JSON")
    unknown = sorted(set(data) - {"scenario", "intensity_percent"})
    if unknown:
        raise ScenarioError(f"Неизвестные ключи в описании сценария: {unknown}")
    scenario = data.get("scenario")
    if scenario not in config.EXPORTER_SCENARIOS:
        raise ScenarioError(f"Сценарий {scenario!r} не поддерживается; допустимы "
                            f"{list(config.EXPORTER_SCENARIOS)}")
    intensity = data.get("intensity_percent")
    if intensity is not None:
        if scenario != "S3":
            raise ScenarioError("intensity_percent задаётся только для S3")
        if isinstance(intensity, bool) or not isinstance(intensity, int) \
                or intensity not in config.QUALITY_S3_INTENSITIES:
            raise ScenarioError(f"Интенсивность S3 {intensity!r} не поддерживается; допустимы "
                                f"{list(config.QUALITY_S3_INTENSITIES)}")
    return {"scenario": scenario, "intensity_percent": intensity}


def read_scenario(path):
    path = Path(path)
    if not path.is_file():
        raise ScenarioError(f"Файл активного сценария {path} не найден; задайте сценарий "
                            "командой python -m src.metrics_exporter switch S0")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise ScenarioError(f"Файл активного сценария {path} не читается: {error}") from error
    return parse_scenario(data)


def write_scenario(path, scenario, intensity=None):
    """Атомарно записывает файл активного сценария (временный файл и os.replace)."""
    spec = parse_scenario({"scenario": scenario, "intensity_percent": intensity})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {key: value for key, value in spec.items() if value is not None}
    descriptor, temp = tempfile.mkstemp(prefix=".scenario-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(data, ensure_ascii=False) + "\n")
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
    return spec


# --- Выборки сценариев ----------------------------------------------------------------------


def _report(path):
    if not path.is_file():
        raise ScenarioError(f"Не найден отчёт {path}")
    try:
        return read_json(path, strict=True)
    except ValueError as error:
        raise ScenarioError(f"Отчёт {path} не читается: {error}") from error


def _percent(rate, name, path):
    try:
        return rate_percent(rate, name)
    except DriftParameterError as error:
        raise ScenarioError(f"{path}: {error}") from error


def _main_s3_intensity(item, degradation, path):
    """Интенсивность основного S3 в процентах после сверки двух отчётов src.generate_drift.

    Файл S3 берётся из scenarios.json, а доля искажения — из degradation_experiment.json,
    поэтому метка intensity подтверждается, только если отчёты описывают один и тот же
    файл (путь и SHA-256), вариант, долю и F1.

    same_data_as_level генератор записывает как первый уровень E0–E4 основного варианта
    с тем же SHA-256 файла. Это совпадение данных, а не долей: при исходных нулях PAY_0
    уровень E1 (25%) может дать тот же CSV, что основной S3 (50%). Поэтому у ссылки
    сверяются SHA-256 данных и собственная доля уровня по его определению, но не
    равенство доли уровня доле основного S3.
    """
    main = degradation["main_s3"]
    rate = main["corruption_rate"]
    consistent = (
        item["file"] == main["file"]
        and item["variant"] == main["variant"]
        and item["parameters"]["corruption_rate"] == rate
        and degradation["parameters"]["corruption_rate"] == rate
        and item["metrics"]["f1"] == main["f1"]
        and item["same_data_as_level"] == main["same_data_as_level"]
    )
    if consistent:
        variants = [variant for variant in degradation["variants"]
                    if variant["variant"] == main["variant"]]
        levels = [level for variant in variants for level in variant["levels"]]
        same_data = [level for level in levels
                     if level["file"]["sha256"] == main["file"]["sha256"]]
        reference = main["same_data_as_level"]
        if reference is None:
            consistent = len(variants) == 1 and not same_data
        else:
            first = same_data[0] if same_data else {}
            consistent = (
                len(variants) == 1
                and first.get("level") == reference
                and first.get("requested_rate")
                == degradation["parameters"]["levels"].get(reference)
            )
    if not consistent:
        raise ScenarioError(f"{path}: основной S3 не согласован со scenarios.json по файлу, "
                            "SHA-256, варианту, доле искажения, F1 или уровню с теми же "
                            "данными; метка intensity не подтверждена")
    return _percent(rate, "main_s3.corruption_rate", path)


def resolve_sample(spec, drift_reports_dir, quality_reports_dir, model_sha256):
    """Файл, SHA-256 и метки сценария по отчётам; отчёт должен относиться к этой модели."""
    drift_reports_dir, quality_reports_dir = Path(drift_reports_dir), Path(quality_reports_dir)
    scenario, intensity = spec["scenario"], spec["intensity_percent"]
    try:
        if intensity is None:
            report_path = drift_reports_dir / "scenarios.json"
            degradation_path = drift_reports_dir / "degradation_experiment.json"
            item = _report(report_path)["scenarios"][scenario]
            degradation = _report(degradation_path)
            if degradation["model"]["model_sha256"] != model_sha256:
                raise ScenarioError(f"{degradation_path}: сценарии рассчитаны другой моделью")
            file = item["file"]
            if scenario == "S3":
                intensity = _main_s3_intensity(item, degradation, degradation_path)
            reports = [report_path, degradation_path]
        else:
            report_path = quality_reports_dir / QUALITY_REPORT
            report = _report(report_path)
            if report["model"]["model_sha256"] != model_sha256:
                raise ScenarioError(f"{report_path}: эксперимент выполнен другой моделью")
            levels = [row for row in report["experiments"]["S3"]["levels"]
                      if row["intensity_percent"] == intensity]
            if len(levels) != 1:
                raise ScenarioError(f"В {report_path} нет уровня S3 {intensity}%")
            if _percent(levels[0]["requested_rate"], "requested_rate", report_path) != intensity:
                raise ScenarioError(f"{report_path}: доля искажения уровня S3 {intensity}% "
                                    "не согласована с его интенсивностью")
            file = levels[0]["file"]
            reports = [report_path]
        path, sha256 = _resolve(file["path"]), file["sha256"]
    except (KeyError, TypeError, IndexError) as error:
        raise ScenarioError(f"Отчёты сценариев имеют неверную структуру: нет {error}") from error
    labels = {"scenario": scenario, "intensity": "" if intensity is None else str(intensity)}
    return {"path": path, "sha256": sha256, "labels": labels, "reports": reports}


def _stamp(paths):
    """Признак неизменности файлов: путь, inode, размер и время изменения."""
    result = []
    for path in paths:
        try:
            stat = Path(path).stat()
        except OSError:
            result.append((str(path), None))
            continue
        result.append((str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return tuple(result)


def _checked_frame(path, expected_sha256, source):
    if not Path(path).is_file():
        raise ScenarioError(f"Файл выборки {path} не найден")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ScenarioError(f"{path}: SHA-256 {actual} не совпадает с {expected_sha256} из "
                            f"{source}; файл изменён")
    return load_split(path)


def f1_score_for(loaded, frame):
    """F1 класса 1 по прогнозам модели при пороге из метаданных и известным меткам."""
    return float(f1_score(frame[config.TARGET_COLUMN], loaded.predict(frame),
                          pos_label=config.POSITIVE_CLASS, zero_division=0))


# --- Коллектор ---------------------------------------------------------------------------


class ModelQualityCollector(Collector):
    """Формирует метрики при каждом сборе; тяжёлый расчёт кэшируется по входным файлам.

    Кэшируется только успешный результат. После ошибки расчёт повторяется при каждом
    следующем сборе, поэтому метрика восстанавливается после временного сбоя без
    изменения файлов и перезапуска; пока ошибка сохраняется, метрика не публикуется.
    """

    def __init__(self, scenario_file=config.ACTIVE_SCENARIO_FILE,
                 processed_dir=config.PROCESSED_DIR, models_dir=config.MODELS_DIR,
                 drift_reports_dir=config.DRIFT_REPORTS_DIR,
                 quality_reports_dir=config.QUALITY_REPORTS_DIR,
                 threshold=config.F1_ALERT_THRESHOLD):
        self.scenario_file = Path(scenario_file)
        self.processed_dir = Path(processed_dir)
        self.models_dir = Path(models_dir)
        self.drift_reports_dir = Path(drift_reports_dir)
        self.quality_reports_dir = Path(quality_reports_dir)
        self.threshold = validate_rate(threshold, "F1_ALERT_THRESHOLD")
        self.model_files = [self.models_dir / config.MODEL_FILE_NAME,
                            self.models_dir / config.METADATA_FILE_NAME]
        self._lock = threading.Lock()
        self._model = (None, None)  # (признак файлов, (модель, SHA-256 .cbm))
        self._reference = (None, None)  # (признак файлов, F1)
        self._score = (None, None)  # (ключ, (метки, F1))
        self._errors = {}  # слот → текст последней ошибки, уже записанной в журнал
        self.calculations = 0  # число выполненных инференсов, для проверки кэша

    def _loaded_model(self):
        stamp = _stamp(self.model_files)
        if self._model[0] != stamp:
            loaded = load_model(self.models_dir)
            self._model = (stamp, (loaded, sha256_file(self.model_files[0])))
        return self._model[1]

    def _cached(self, slot, key, compute):
        """Успешный результат для ключа входов; исключение не кэшируется, а пробрасывается.

        Каждый сбой — новое исключение текущего расчёта, поэтому traceback не накапливается.
        """
        cached_key, value = getattr(self, slot)
        if cached_key == key:
            return value
        setattr(self, slot, (None, None))  # результат для прежних входов не публикуется
        try:
            value = compute()
        except Exception as error:  # noqa: BLE001 — любая ошибка делает метрику недоступной
            self._failed(slot, error)
            raise
        setattr(self, slot, (key, value))
        self._log(slot, value)
        return value

    @staticmethod
    def _name(slot):
        return "F1 Reference" if slot == "_reference" else "F1 активного сценария"

    def _failed(self, slot, error):
        """Ошибка пишется в журнал один раз, пока не изменится её текст или не будет успеха."""
        message = str(error)
        if self._errors.get(slot) != message:
            self._errors[slot] = message
            logger.error("%s недоступен: %s", self._name(slot), message)

    def _log(self, slot, value):
        if self._errors.pop(slot, None) is not None:
            logger.info("%s снова рассчитывается", self._name(slot))
        if slot == "_reference":
            logger.info("%s = %.6f", self._name(slot), value)
        else:
            labels, f1 = value
            intensity = f" ({labels['intensity']}%)" if labels["intensity"] else ""
            logger.info("Сценарий %s%s: %s = %.6f", labels["scenario"], intensity,
                        SCORE_METRIC, f1)

    def reference_f1(self):
        path = self.processed_dir / "reference.csv"

        def compute():
            loaded, _ = self._loaded_model()
            expected = loaded.metadata["split"]["files"]["reference"]["sha256"]
            frame = _checked_frame(path, expected, "метаданных модели")
            self.calculations += 1
            return f1_score_for(loaded, frame)

        return self._cached("_reference", _stamp([path, *self.model_files]), compute)

    def scenario_f1(self):
        """Метки и F1 активного сценария; при любой ошибке — исключение."""
        try:
            spec = read_scenario(self.scenario_file)
            loaded, model_sha256 = self._loaded_model()
            sample = resolve_sample(spec, self.drift_reports_dir, self.quality_reports_dir,
                                    model_sha256)
        except Exception as error:  # noqa: BLE001
            self._score = (None, None)
            self._failed("_score", error)
            raise
        key = (tuple(spec.items()), _stamp([sample["path"], *sample["reports"],
                                            *self.model_files]))

        def compute():
            frame = _checked_frame(sample["path"], sample["sha256"], "отчёта сценариев")
            self.calculations += 1
            return sample["labels"], f1_score_for(loaded, frame)

        return self._cached("_score", key, compute)

    def collect(self):
        with self._lock:
            threshold = GaugeMetricFamily(
                THRESHOLD_METRIC, "Порог алерта по F1 класса 1 (config.F1_ALERT_THRESHOLD)")
            threshold.add_metric([], self.threshold)
            yield threshold
            try:
                value = self.reference_f1()
            except Exception:  # noqa: BLE001 — метрика не публикуется
                pass
            else:
                reference = GaugeMetricFamily(
                    REFERENCE_METRIC, "F1 класса 1 на Reference по прогнозам сохранённой модели")
                reference.add_metric([], value)
                yield reference
            try:
                labels, value = self.scenario_f1()
            except Exception:  # noqa: BLE001 — актуального F1 нет, метрика отсутствует
                return
            score = GaugeMetricFamily(
                SCORE_METRIC, "F1 класса 1 активного сценария по прогнозам сохранённой модели",
                labels=SCORE_LABELS)
            score.add_metric([labels[name] for name in SCORE_LABELS], value)
            yield score


def build_registry(collector):
    registry = CollectorRegistry()
    registry.register(collector)
    return registry


# --- CLI ---------------------------------------------------------------------------------


def serve(args):
    collector = ModelQualityCollector(args.scenario_file, args.processed_dir, args.models_dir,
                                      args.drift_reports_dir, args.quality_reports_dir)
    registry = build_registry(collector)
    list(collector.collect())  # первичный расчёт до первого сбора Prometheus
    server, _ = start_http_server(args.port, args.host, registry)
    logger.info("Метрики доступны на http://%s:%s/metrics; файл сценария %s",
                args.host, server.server_port, args.scenario_file)
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    stop.wait()
    server.shutdown()
    server.server_close()
    logger.info("Экспортёр остановлен")
    return 0


def switch(args):
    try:
        spec = write_scenario(args.scenario_file, args.scenario, args.intensity)
    except (ScenarioError, OSError) as error:
        print(f"Ошибка переключения сценария: {error}", file=sys.stderr)
        return 1
    intensity = spec["intensity_percent"]
    suffix = "" if intensity is None else f", интенсивность {intensity}%"
    print(f"Активный сценарий: {spec['scenario']}{suffix} ({args.scenario_file})")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Экспортёр F1 модели для Prometheus")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("serve", help="запустить HTTP-сервер /metrics")
    run_parser.add_argument("--host", default="127.0.0.1",
                            help="адрес прослушивания (по умолчанию 127.0.0.1)")
    run_parser.add_argument("--port", type=int, default=config.EXPORTER_PORT)
    run_parser.add_argument("--processed-dir", default=config.PROCESSED_DIR, type=Path)
    run_parser.add_argument("--models-dir", default=config.MODELS_DIR, type=Path)
    run_parser.add_argument("--drift-reports-dir", default=config.DRIFT_REPORTS_DIR, type=Path)
    run_parser.add_argument("--quality-reports-dir", default=config.QUALITY_REPORTS_DIR,
                            type=Path)
    switch_parser = commands.add_parser("switch", help="задать активный сценарий")
    switch_parser.add_argument("scenario", choices=config.EXPORTER_SCENARIOS)
    switch_parser.add_argument("--intensity", type=int, default=None,
                               help="интенсивность S3 в процентах: 0, 10, …, 100")
    for sub in (run_parser, switch_parser):
        sub.add_argument("--scenario-file", default=config.ACTIVE_SCENARIO_FILE, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return serve(args) if args.command == "serve" else switch(args)


if __name__ == "__main__":
    sys.exit(main())
