"""Исследование зависимости F1 от PSI: python -m src.quality_experiment.

Два эксперимента на одной сохранённой модели CatBoost с порогом из её метаданных:

- S2, Target Drift: выборки одинакового размера из Current с долями дефолтов
  config.QUALITY_S2_TARGET_RATES; отбор существующих строк без возвращения, метки
  не изменяются;
- S3, деградация качества: 11 уровней интенсивности config.QUALITY_S3_INTENSITIES
  механизмом src.drift.corrupt_pay_status с той же перестановкой, вариантом и
  random_state, что основной S3 src.generate_drift; отборы вложены.

Для каждой выборки F1 класса 1 рассчитывается по прогнозам модели, PSI — встроенным
методом Evidently (src.monitor_drift.compare) относительно неизменной Reference.
PSI и F1 относятся к одному и тому же файлу: выборка сохраняется, перечитывается
штатным load_split, её SHA-256 записывается вместе с результатами. Уровни 0%, 50%
и 100% сверяются с уровнями E0, E2 и E4 эксперимента src.generate_drift.

По результатам проверяется порог алерта config.F1_ALERT_THRESHOLD и оценивается,
можно ли обосновать критический PSI. Выборки и отчёты формируются во временных
каталогах и только после проверки заменяют прежний комплект; выборки предыдущих
этапов не изменяются.
"""

import argparse
import csv
import math
import shutil
import sys
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from src import config  # noqa: E402
from src.artifacts import (  # noqa: E402
    environment_versions,
    read_json,
    relative_path,
    sha256_file,
    to_jsonable,
    write_json,
)
from src.data import DataValidationError, load_split  # noqa: E402
from src.drift import (  # noqa: E402
    DriftParameterError,
    _round_half_up,
    check_nested,
    check_s3,
    corrupt_pay_status,
    corruption_order,
    f1_drop,
    rate_percent,
    validate_current,
    validate_random_state,
    validate_rate,
)
from src.generate_drift import (  # noqa: E402
    DriftOutputError,
    _evaluate,
    _missing_dirs,
    replace_output_set,
    verify_current_checksum,
)
from src.modeling import FeatureValidationError, load_model, predict_labels  # noqa: E402
from src.monitor_drift import (  # noqa: E402
    DEGRADATION_REPORT,
    RESULTS_FILE_NAME as EVIDENTLY_RESULTS_FILE_NAME,
    SCENARIOS_REPORT,
    MonitoringInputError,
    collect_inputs,
    compare,
    monitoring_settings,
)

SCHEMA_VERSION = 1
S2_CSV = "s2_target_drift.csv"
S3_CSV = "s3_degradation.csv"
S2_FIGURE = "s2_f1_vs_psi.png"
S3_FIGURE = "s3_f1_vs_psi.png"
THRESHOLDS_JSON = "f1_alert_threshold.json"
RESULTS_JSON = "quality_experiment.json"
# JSON с полными результатами переносится последним.
REPORT_NAMES = (S2_CSV, S3_CSV, S2_FIGURE, S3_FIGURE, THRESHOLDS_JSON, RESULTS_JSON)
STAGING_PREFIX = ".quality-staging-"
F1_CHANGE_DEFINITION = "f1_change = F1(выборка) - F1(S0); отрицательное значение — снижение F1"
F1_DROP_DEFINITION = ("f1_drop = F1(S0) - F1(уровень), как в src.generate_drift; "
                      "положительное значение — снижение F1")
# Критерий отсутствия выраженной точки перелома (см. psi_analysis).
LINEAR_R2_MIN = 0.95

SERIES_COLOR = "#2a78d6"
TEXT_COLOR = "#0b0b0b"
MUTED_COLOR = "#52514e"
GRID_COLOR = "#e4e3df"


class QualityExperimentError(RuntimeError):
    """Результаты эксперимента не согласованы с входными артефактами или между собой."""


def _rel(path):
    return relative_path(path, config.PROJECT_ROOT)


def percent(rate):
    """Доля в целых процентах для имён и подписей: 0.22 -> 22."""
    return int(round(float(rate) * 100))


def s2_file_name(rate):
    return f"s2_target_r{percent(rate):02d}.csv"


def s3_file_name(variant, intensity):
    return f"s3_{variant}_i{int(intensity):03d}.csv"


def data_file_names(variant, rates=config.QUALITY_S2_TARGET_RATES,
                    intensities=config.QUALITY_S3_INTENSITIES):
    return ([s2_file_name(rate) for rate in rates]
            + [s3_file_name(variant, intensity) for intensity in intensities])


# --- S2: доля дефолтов при одинаковом размере выборок -------------------------------------


def s2_counts(size, target_rate):
    """Число объектов классов 1 и 0 в выборке размера size: round_half_up(rate × size)."""
    rate = validate_rate(target_rate, "target_rate", low_inclusive=False, high_inclusive=False)
    positives = _round_half_up(Fraction(rate) * int(size))
    return {"class_1": positives, "class_0": int(size) - positives}


def s2_sample_size(positives, negatives, rates):
    """Наибольший общий размер выборок, достижимый для всех долей без возвращения."""
    for size in range(int(positives) + int(negatives), 0, -1):
        counts = [s2_counts(size, rate) for rate in rates]
        if all(0 < c["class_1"] <= positives and 0 < c["class_0"] <= negatives for c in counts):
            return size
    raise DriftParameterError(f"Доли {list(rates)} недостижимы: нужны оба класса в Current")


def target_rate_sample(current, target_rate, size, random_state):
    """Отбор существующих строк без возвращения до доли класса 1 target_rate.

    Для каждого класса по random_state строится одна перестановка его позиций, и для
    любой доли берутся её начальные элементы. Признаки и метки не изменяются, порядок
    строк Current сохраняется.
    """
    validate_current(current)
    state = validate_random_state(random_state)
    target = current[config.TARGET_COLUMN].to_numpy()
    rng = np.random.default_rng(state)
    orders = {cls: rng.permutation(np.flatnonzero(target == cls))
              for cls in (config.NEGATIVE_CLASS, config.POSITIVE_CLASS)}
    counts = s2_counts(size, target_rate)
    if (counts["class_1"] > len(orders[config.POSITIVE_CLASS])
            or counts["class_0"] > len(orders[config.NEGATIVE_CLASS])):
        raise DriftParameterError(f"Размер {size} при доле {target_rate} недостижим")
    kept = np.sort(np.concatenate([orders[config.NEGATIVE_CLASS][:counts["class_0"]],
                                   orders[config.POSITIVE_CLASS][:counts["class_1"]]]))
    return current.iloc[kept].reset_index(drop=True)


# --- Оценка выборки -----------------------------------------------------------------------


def _save_and_reload(frame, staging_dir, final_dir, name):
    """Пишет CSV во временный каталог, перечитывает load_split; PSI и F1 считаются по файлу."""
    path = staging_dir / name
    frame.to_csv(path, index=False, lineterminator="\n")
    reloaded = load_split(path)
    if not reloaded.equals(frame):
        raise DataValidationError(f"Сохранённый файл {name} не совпадает с выборкой")
    return reloaded, {"path": _rel(final_dir / name), "sha256": sha256_file(path)}


def evaluate_sample(loaded, reference, frame):
    """Метрики модели при пороге из метаданных и PSI Evidently относительно Reference."""
    metrics = _evaluate(loaded, frame)
    _, drift = compare(reference, frame)
    return metrics, drift


def _drift_summary(drift, columns):
    return {
        "psi": {column: drift["features"][column]["psi"] for column in columns},
        "drift_detected": {column: drift["features"][column]["drift_detected"]
                           for column in columns},
        "drifted_features": drift["drifted_features"],
        "dataset_drift_detected": drift["dataset_drift"]["detected"],
        "psi_target": drift["target_drift"]["psi"],
        "target_drift_detected": drift["target_drift"]["detected"],
    }


# --- Анализ порогов ----------------------------------------------------------------------


def _round2(value):
    return float(Decimal(repr(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _linear_r2(x, y):
    x, y = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    slope, intercept = np.polyfit(x, y, 1)
    residual = float(((y - (slope * x + intercept)) ** 2).sum())
    total = float(((y - y.mean()) ** 2).sum())
    return {"slope": float(slope), "intercept": float(intercept),
            "r2": 1.0 - residual / total if total else 1.0}


def cv_f1_at_threshold(oof, threshold):
    """F1 класса 1 по фолдам OOF-прогнозов Train при пороге модели (без переобучения)."""
    values = []
    for fold in sorted(oof["fold"].unique()):
        part = oof[oof["fold"] == fold]
        labels = predict_labels(part["proba"].to_numpy(), threshold)
        values.append(float(f1_score(part[config.TARGET_COLUMN], labels, pos_label=1,
                                     zero_division=0)))
    array = np.asarray(values)
    return {"values": values, "mean": float(array.mean()), "std": float(array.std(ddof=1)),
            "std_ddof": 1, "min": float(array.min()), "max": float(array.max())}


def threshold_analysis(threshold, f1_reference, cv, f1_s0, main_s3, s2_levels, s3_levels):
    """Проверяет порог алерта по фактическим результатам; алерт — при F1 < порога."""
    f1_s3 = main_s3["f1"]
    midpoint = (f1_s0 + f1_s3) / 2
    below_s3 = [row["intensity_percent"] for row in s3_levels if row["f1"] < threshold]
    first_below = next((row for row in s3_levels if row["f1"] < threshold), None)
    folds = cv.get("f1_at_model_threshold") if cv else None
    return {
        "metric": "ml_model_f1_threshold",
        "threshold": threshold,
        "source": "src/config.py: F1_ALERT_THRESHOLD",
        "alert_condition": "ml_model_f1_score < ml_model_f1_threshold устойчиво в течение for",
        "selection_rule": ("середина интервала между F1(S0) и F1(основной S3), "
                           "округлённая до 0.01 по правилу half-up"),
        "rule_midpoint": midpoint,
        "rule_value": _round2(midpoint),
        "matches_selection_rule": _round2(midpoint) == threshold,
        "inputs": {
            "f1_reference": f1_reference,
            "f1_s0": f1_s0,
            "f1_main_s3": f1_s3,
            "main_s3": {key: main_s3[key] for key in ("variant", "intensity_percent", "file")},
            "cross_validation": cv,
        },
        "checks": {
            "s0_not_alerting": f1_s0 >= threshold,
            "main_s3_alerting": f1_s3 < threshold,
            "separates_s0_and_main_s3": f1_s0 >= threshold > f1_s3,
            "reference_not_alerting": f1_reference >= threshold,
            "s2_levels_alerting": [row["target_rate"] for row in s2_levels
                                   if row["f1"] < threshold],
            "s3_levels_alerting": below_s3,
            "cv_folds_below_threshold": (sum(value < threshold for value in folds["values"])
                                         if folds else None),
        },
        "margins": {
            "s0_minus_threshold": f1_s0 - threshold,
            "threshold_minus_main_s3": threshold - f1_s3,
            "reference_minus_threshold": f1_reference - threshold,
            "s0_minus_threshold_in_cv_std": ((f1_s0 - threshold) / folds["std"]
                                             if folds else None),
        },
        "first_s3_level_below_threshold": None if first_below is None else {
            "intensity_percent": first_below["intensity_percent"],
            "f1": first_below["f1"],
            "psi": first_below["psi"],
        },
    }


def psi_analysis(s3_levels, s2_levels, feature):
    """Описательный анализ F1 от PSI; критический PSI автоматически не назначается.

    Выраженной точкой перелома считается участок, где F1 практически не меняется при
    росте PSI, а затем резко снижается. Перелом считается неустановленным, если F1
    по уровням не возрастает, линейная модель F1 от интенсивности объясняет не менее
    LINEAR_R2_MIN дисперсии и снижение начинается уже с первого ненулевого уровня.
    В остальных случаях требуется ручной анализ; значение критического PSI модуль
    не назначает ни в одном случае.
    """
    intensity = [row["intensity_percent"] for row in s3_levels]
    f1 = [row["f1"] for row in s3_levels]
    psi = [row["psi"][feature] for row in s3_levels]
    steps = [{
        "from_percent": intensity[i], "to_percent": intensity[i + 1],
        "psi_from": psi[i], "psi_to": psi[i + 1],
        "f1_change": f1[i + 1] - f1[i],
        "f1_change_per_psi": ((f1[i + 1] - f1[i]) / (psi[i + 1] - psi[i])
                              if psi[i + 1] != psi[i] else None),
    } for i in range(len(s3_levels) - 1)]
    non_increasing = all(step["f1_change"] <= 0 for step in steps)
    by_intensity = _linear_r2(intensity, f1)
    by_psi = _linear_r2(psi, f1)
    by_log_psi = _linear_r2(np.log(psi), f1)
    starts_immediately = len(f1) > 1 and f1[1] < f1[0]
    no_break = non_increasing and by_intensity["r2"] >= LINEAR_R2_MIN and starts_immediately
    s2_f1 = [row["f1"] for row in s2_levels]
    s2_psi = [row["psi_target"] for row in s2_levels]
    return {
        "feature": feature,
        "f1_non_increasing": non_increasing,
        "decline_starts_at_first_nonzero_level": starts_immediately,
        "linear_fit_f1_by_intensity_percent": by_intensity,
        "linear_fit_f1_by_psi": by_psi,
        "linear_fit_f1_by_ln_psi": by_log_psi,
        "steps": steps,
        "break_point_rule": (
            f"перелом не установлен, если F1 не возрастает, R² линейной модели F1 от "
            f"интенсивности >= {LINEAR_R2_MIN} и снижение начинается с первого ненулевого "
            "уровня; иначе требуется ручной анализ"),
        "break_point_found": False if no_break else None,
        "s2_f1_increases_with_target_psi": all(
            b > a for a, b in zip(s2_f1, s2_f1[1:])) and all(
            b > a for a, b in zip(s2_psi, s2_psi[1:])),
        "critical_psi": {
            "determined": False,
            "value": None,
            "reason": (
                "F1 снижается с первого уровня искажения приблизительно линейно по "
                "интенсивности, а PSI растёт нелинейно; участка без снижения F1 с последующим "
                "резким падением нет. В S2 PSI целевой переменной растёт вместе с F1. "
                "Достаточных оснований для критического PSI нет"
                if no_break else
                "критерий отсутствия перелома не выполнен; требуется ручной анализ, "
                "значение критического PSI автоматически не назначается"),
        },
    }


def thresholds_overview(classification_threshold):
    return {
        "classification_threshold": {
            "value": classification_threshold, "rule": config.THRESHOLD_RULE,
            "source": "models/model_metadata.json: threshold.value",
            "purpose": "класс 1 при proba >= порога; в задаче не изменяется"},
        "evidently_feature_psi_threshold": {
            "value": config.FEATURE_DRIFT_THRESHOLD, "source": "src/config.py",
            "purpose": "технический порог дрейфа признака Evidently, psi >= порога"},
        "evidently_dataset_drift_share": {
            "value": config.DATASET_DRIFT_SHARE, "source": "src/config.py",
            "purpose": "дрейф датасета при доле признаков с дрейфом >= 0.5"},
        "evidently_target_psi_threshold": {
            "value": config.TARGET_DRIFT_THRESHOLD, "source": "src/config.py",
            "purpose": "технический порог Target Drift Evidently"},
        "experimental_critical_psi": {
            "value": None, "source": "psi_analysis.critical_psi",
            "purpose": "результат исследования, не промышленный норматив"},
        "f1_alert_threshold": {
            "value": config.F1_ALERT_THRESHOLD, "source": "src/config.py: F1_ALERT_THRESHOLD",
            "purpose": "порог алерта ModelF1Degradation через метрику ml_model_f1_threshold"},
    }


# --- CSV и графики -----------------------------------------------------------------------


S2_COLUMNS = ["level", "target_rate", "actual_rate", "rows", "positives", "negatives",
              "psi_target", "target_drift_detected", "f1", "f1_change", "precision",
              "recall", "file", "sha256"]


def s3_columns(features):
    return ["level", "intensity_percent", "requested_rate", "selected_rows", "selected_share",
            "rows_actually_changed", "rows_actually_changed_share",
            *[f"psi_{feature}" for feature in features],
            *[f"drift_{feature}" for feature in features],
            "dataset_drift_detected", "psi_target", "f1", "f1_change", "f1_drop",
            "below_f1_alert_threshold", "file", "sha256"]


def s2_rows(levels):
    return [{"level": row["id"], **{key: row[key] for key in S2_COLUMNS[1:-2]},
             "file": row["file"]["path"], "sha256": row["file"]["sha256"]} for row in levels]


def s3_rows(levels, features):
    rows = []
    for row in levels:
        item = {"level": row["id"]}
        for key in ("intensity_percent", "requested_rate", "selected_rows", "selected_share",
                    "rows_actually_changed", "rows_actually_changed_share"):
            item[key] = row[key]
        item.update({f"psi_{f}": row["psi"][f] for f in features})
        item.update({f"drift_{f}": row["drift_detected"][f] for f in features})
        for key in ("dataset_drift_detected", "psi_target", "f1", "f1_change", "f1_drop",
                    "below_f1_alert_threshold"):
            item[key] = row[key]
        item.update({"file": row["file"]["path"], "sha256": row["file"]["sha256"]})
        rows.append(item)
    return rows


def _cell(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_table(path, columns, rows):
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row[column]) for column in columns])


def check_table(path, columns, rows):
    """CSV содержит те же значения, что и JSON (числа сравниваются точно)."""
    with open(path, encoding="utf-8", newline="") as stream:
        table = list(csv.reader(stream))
    if table[0] != columns or len(table) - 1 != len(rows):
        raise DriftOutputError(f"{path.name}: неверные столбцы или число строк")
    for line, row in zip(table[1:], rows):
        if len(line) != len(columns) or line != [_cell(row[c]) for c in columns]:
            raise DriftOutputError(f"{path.name}: строка {line[:1]} не совпадает с JSON")


def _style(ax):
    ax.tick_params(colors=MUTED_COLOR, labelsize=9)
    ax.grid(color=GRID_COLOR, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)


def _reference_lines(ax, f1_s0, threshold, psi_threshold, psi_label):
    ax.axhline(f1_s0, color=MUTED_COLOR, linewidth=1, linestyle=":", zorder=2,
               label=f"F1 S0 = {f1_s0:.4f}")
    ax.axhline(threshold, color=TEXT_COLOR, linewidth=1.2, linestyle="--", zorder=2,
               label=f"порог алерта F1 = {threshold}")
    ax.axvline(psi_threshold, color=MUTED_COLOR, linewidth=1, linestyle="-.", zorder=2,
               label=f"технический порог {psi_label} = {psi_threshold}")


def plot_s2(levels, f1_s0, threshold, path):
    fig, ax = plt.subplots(figsize=(8, 5.2), constrained_layout=True)
    x = [row["psi_target"] for row in levels]
    y = [row["f1"] for row in levels]
    ax.plot(x, y, color=SERIES_COLOR, linewidth=2, marker="o", markersize=8, zorder=3)
    for row in levels:
        ax.annotate(f"{percent(row['target_rate'])}% дефолтов\nF1 {row['f1']:.4f}",
                    (row["psi_target"], row["f1"]), textcoords="offset points",
                    xytext=(8, 6), fontsize=8, color=TEXT_COLOR)
    _reference_lines(ax, f1_s0, threshold, config.TARGET_DRIFT_THRESHOLD, "PSI target")
    ax.set_ylim(min([threshold, *y]) - 0.03, max(y) + 0.03)
    ax.set_xlim(-0.02, max(x) * 1.25)
    ax.set_xlabel("PSI целевой переменной относительно Reference (Evidently)",
                  color=MUTED_COLOR, fontsize=9)
    ax.set_ylabel("F1 класса 1 (дефолт)", color=MUTED_COLOR, fontsize=9)
    ax.set_title(f"S2, Target Drift: F1 от PSI target, выборки по {levels[0]['rows']} строк",
                 color=TEXT_COLOR, fontsize=11)
    _style(ax)
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=MUTED_COLOR)
    fig.supxlabel("Рост F1 вызван ростом доли положительного класса и не означает улучшения "
                  "модели. Модель и порог классификации неизменны.",
                  color=MUTED_COLOR, fontsize=8)
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


def plot_s3(levels, feature, f1_s0, threshold, main_percent, path):
    fig, ax = plt.subplots(figsize=(8, 5.2), constrained_layout=True)
    x = [row["psi"][feature] for row in levels]
    y = [row["f1"] for row in levels]
    ax.plot(x, y, color=SERIES_COLOR, linewidth=2, marker="o", markersize=8, zorder=3)
    for row in levels:
        label = f"{row['intensity_percent']}%"
        if row["intensity_percent"] == main_percent:
            label += " (основной S3)"
        ax.annotate(label, (row["psi"][feature], row["f1"]), textcoords="offset points",
                    xytext=(7, 4), fontsize=8, color=TEXT_COLOR)
    _reference_lines(ax, f1_s0, threshold, config.FEATURE_DRIFT_THRESHOLD, f"PSI {feature}")
    ax.set_xscale("log")
    ax.set_ylim(min([threshold, *y]) - 0.02, max([f1_s0, *y]) + 0.02)
    ax.set_xlabel(f"PSI {feature} относительно Reference (Evidently), логарифмическая шкала",
                  color=MUTED_COLOR, fontsize=9)
    ax.set_ylabel("F1 класса 1 (дефолт)", color=MUTED_COLOR, fontsize=9)
    ax.set_title(f"S3, деградация: F1 от PSI {feature}, интенсивность искажения 0–100%",
                 color=TEXT_COLOR, fontsize=11)
    _style(ax)
    ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=MUTED_COLOR)
    fig.supxlabel(f"Подписи — заданная доля строк, у которых {feature} заменён на "
                  f"{config.CORRUPTION_VALUE}. Модель и порог классификации неизменны.",
                  color=MUTED_COLOR, fontsize=8)
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


# --- Входные данные и сопоставимость ------------------------------------------------------


def _optional_json(path):
    path = Path(path)
    return read_json(path, strict=True) if path.is_file() else None


def _cross_validation(reports_dir, threshold):
    """Результаты кросс-валидации из отчётов обучения; без них — None."""
    cv_path = Path(reports_dir) / "cross_validation.json"
    oof_path = Path(reports_dir) / "oof_predictions.csv"
    if not cv_path.is_file() or not oof_path.is_file():
        return None, []
    cv = read_json(cv_path, strict=True)
    oof = pd.read_csv(oof_path)
    return {
        "f1_at_0_5": {key: cv["f1_at_0_5"][key] for key in ("values", "mean", "std", "min",
                                                            "max")},
        "f1_at_model_threshold": cv_f1_at_threshold(oof, threshold),
        "note": ("F1 при пороге модели рассчитан по сохранённым OOF-прогнозам Train; порог "
                 "подбирался по этим же прогнозам, поэтому оценка оптимистична"),
        "sources": {_rel(cv_path): sha256_file(cv_path), _rel(oof_path): sha256_file(oof_path)},
    }, [cv_path, oof_path]


def _reference_quality(reports_dir, f1_reference):
    path = Path(reports_dir) / "reference_metrics.json"
    recorded = _optional_json(path)
    if recorded is None:
        return None, []
    if not math.isclose(recorded["f1"], f1_reference, rel_tol=0, abs_tol=1e-12):
        raise QualityExperimentError(
            f"F1 Reference {f1_reference} не совпадает с {recorded['f1']} из {path}")
    return {"path": _rel(path), "f1": recorded["f1"], "matches": True}, [path]


def comparability(s3_levels, variant, degradation, evidently):
    """Уровни, совпадающие по варианту и интенсивности с E0–E4, совпадают по файлу, F1 и PSI."""
    levels = next(item for item in degradation["variants"] if item["variant"] == variant)
    by_rate = {Fraction(level["requested_rate"]): level for level in levels["levels"]}
    psi_by_sha = {}
    if evidently is not None:
        psi_by_sha = {(row["variant"], row["level"], row["sha256"]): row
                      for row in evidently["s3_levels"]}
    checks = []
    for row in s3_levels:
        level = by_rate.get(Fraction(row["intensity_percent"], 100))
        if level is None:
            continue
        same_file = level["file"]["sha256"] == row["file"]["sha256"]
        same_f1 = level["f1"] == row["f1"]
        item = {"intensity_percent": row["intensity_percent"], "level": level["level"],
                "previous_file": level["file"], "same_file_sha256": same_file,
                "previous_f1": level["f1"], "same_f1": same_f1}
        monitored = psi_by_sha.get((variant, level["level"], level["file"]["sha256"]))
        if monitored is None:
            item["previous_psi"] = None
            item["same_psi"] = None
        else:
            item["previous_psi"] = monitored["changed_features_psi"]
            item["same_psi"] = all(
                math.isclose(monitored["changed_features_psi"][f], row["psi"][f],
                             rel_tol=1e-12, abs_tol=1e-15) for f in row["psi"])
        if not (same_file and same_f1 and item["same_psi"] is not False):
            raise QualityExperimentError(
                f"Уровень {row['intensity_percent']}% не совпадает с {level['level']} "
                f"эксперимента src.generate_drift: {item}")
        checks.append(item)
    return {
        "rule": ("уровень сопоставляется с E0–E4 того же варианта по заданной доле; файл "
                 "совпадает по SHA-256, F1 — точно, PSI — с drift_monitoring.json того же файла"),
        "evidently_report_used": evidently is not None,
        "levels": checks,
    }


def check_output_paths(data_dir, reports_dir, names, protected):
    """Выходные каталоги допустимы, итоговые файлы — не ссылки, не каталоги и не входы."""
    _missing_dirs(data_dir)
    _missing_dirs(reports_dir)
    protected = {Path(path).resolve() for path in protected}
    targets = ([Path(data_dir) / name for name in names]
               + [Path(reports_dir) / name for name in REPORT_NAMES])
    for target in targets:
        if target.is_symlink():
            raise DriftOutputError(f"Выходной файл {target} является символьной ссылкой")
        if target.is_dir():
            raise DriftOutputError(f"Выходной путь {target} является каталогом")
        if target.resolve() in protected:
            raise DriftOutputError(f"Выходной файл {target} указывает на входной артефакт")
    if len({target.resolve() for target in targets}) != len(targets):
        raise DriftOutputError("Выходные файлы эксперимента указывают на один и тот же путь")


# --- Запуск ------------------------------------------------------------------------------


def _s2_record(rate, frame, file, metrics, drift, f1_s0, threshold):
    balance = frame[config.TARGET_COLUMN].value_counts()
    return {
        "id": f"S2_R{percent(rate):02d}", "target_rate": rate,
        "actual_rate": float(frame[config.TARGET_COLUMN].mean()), "rows": int(len(frame)),
        "positives": int(balance.get(config.POSITIVE_CLASS, 0)),
        "negatives": int(balance.get(config.NEGATIVE_CLASS, 0)),
        "psi_target": drift["target_drift"]["psi"],
        "target_drift_detected": drift["target_drift"]["detected"],
        "f1": metrics["f1"], "f1_change": metrics["f1"] - f1_s0,
        "precision": metrics["precision"], "recall": metrics["recall"],
        "below_f1_alert_threshold": metrics["f1"] < threshold,
        "drift": _drift_summary(drift, config.MODEL_FEATURES),
        "metrics": metrics, "file": file,
    }


def _s3_record(variant, intensity, info, file, metrics, drift, f1_s0, threshold):
    columns = info["columns"]
    summary = _drift_summary(drift, columns)
    return {
        "id": f"S3_{variant}_I{intensity:03d}", "variant": variant, "columns": columns,
        "intensity_percent": intensity, "requested_rate": info["requested_rate"],
        **{key: info[key] for key in (
            "random_state", "replacement_value", "rows", "selected_rows", "selected_share",
            "rows_actually_changed", "rows_actually_changed_share",
            "selected_rows_already_equal_value", "cells_actually_changed",
            "cells_actually_changed_share", "changed_cells_by_column")},
        "psi": summary["psi"], "drift_detected": summary["drift_detected"],
        "drifted_features": summary["drifted_features"],
        "dataset_drift_detected": summary["dataset_drift_detected"],
        "psi_target": summary["psi_target"],
        "f1": metrics["f1"], "f1_change": metrics["f1"] - f1_s0,
        "f1_drop": f1_drop(f1_s0, metrics["f1"]),
        "below_f1_alert_threshold": metrics["f1"] < threshold,
        "metrics": metrics, "file": file,
    }


def run(processed_dir=config.PROCESSED_DIR, models_dir=config.MODELS_DIR,
        drift_reports_dir=config.DRIFT_REPORTS_DIR, evidently_dir=config.EVIDENTLY_REPORTS_DIR,
        training_reports_dir=config.REPORTS_DIR, data_output_dir=config.QUALITY_DATA_DIR,
        output_dir=config.QUALITY_REPORTS_DIR, threshold=config.F1_ALERT_THRESHOLD):
    processed_dir, drift_reports_dir = Path(processed_dir), Path(drift_reports_dir)
    data_output_dir, output_dir = Path(data_output_dir), Path(output_dir)
    inputs = collect_inputs(processed_dir, models_dir, drift_reports_dir)
    threshold = validate_rate(threshold, "F1_ALERT_THRESHOLD")
    scenarios = read_json(drift_reports_dir / SCENARIOS_REPORT, strict=True)
    degradation = read_json(drift_reports_dir / DEGRADATION_REPORT, strict=True)
    loaded = load_model(models_dir)
    if loaded.threshold != inputs["model"]["threshold"]:
        raise QualityExperimentError("Порог загруженной модели не совпадает с метаданными")
    current_path = processed_dir / "current.csv"
    verify_current_checksum(current_path, loaded.metadata)
    current = load_split(current_path)
    main = degradation["main_s3"]
    variant, columns = main["variant"], list(main["columns"])
    if config.CORRUPTION_VARIANTS.get(variant) != columns:
        raise MonitoringInputError(f"Вариант основного S3 {variant!r} с признаками {columns} "
                                   "не предусмотрен")
    random_state = validate_random_state(degradation["parameters"]["random_state"])
    main_percent = rate_percent(main["corruption_rate"], "main_s3.corruption_rate")
    if main_percent not in config.QUALITY_S3_INTENSITIES:
        raise QualityExperimentError(
            f"Интенсивность основного S3 {main['corruption_rate']} не входит в эксперимент")

    evidently_path = Path(evidently_dir) / EVIDENTLY_RESULTS_FILE_NAME
    evidently = _optional_json(evidently_path)
    if evidently is not None and (evidently["model"]["model_sha256"]
                                  != inputs["model"]["model_sha256"]
                                  or evidently["reference"]["sha256"]
                                  != inputs["reference_info"]["sha256"]):
        evidently = None  # отчёт мониторинга относится к другой модели или Reference
    names = data_file_names(variant)
    guarded = [*inputs["guarded"], current_path]
    check_output_paths(data_output_dir, output_dir, names, guarded)
    reference = inputs["reference"]
    snapshots = (reference.copy(deep=True), current.copy(deep=True))
    checksums_before = {_rel(path): sha256_file(path) for path in guarded}

    data_output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_data = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=data_output_dir))
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=output_dir))
    try:
        s0_plan = next(plan for plan in inputs["plans"] if plan["id"] == "S0")
        s0 = load_split(s0_plan["path"])
        s0_metrics, s0_drift = evaluate_sample(loaded, reference, s0)
        f1_s0 = s0_metrics["f1"]
        if f1_s0 != scenarios["scenarios"]["S0"]["metrics"]["f1"]:
            raise QualityExperimentError("F1 S0 не совпадает с scenarios.json")
        baseline = {"scenario": "S0", "file": s0_plan["file"], "rows": int(len(s0)),
                    "f1": f1_s0, "metrics": s0_metrics,
                    "drift": _drift_summary(s0_drift, config.MODEL_FEATURES)}

        target = current[config.TARGET_COLUMN]
        positives = int((target == config.POSITIVE_CLASS).sum())
        size = s2_sample_size(positives, len(target) - positives,
                              config.QUALITY_S2_TARGET_RATES)
        s2_levels = []
        for rate in config.QUALITY_S2_TARGET_RATES:
            frame = target_rate_sample(current, rate, size, random_state)
            frame, file = _save_and_reload(frame, staging_data, data_output_dir,
                                           s2_file_name(rate))
            metrics, drift = evaluate_sample(loaded, reference, frame)
            s2_levels.append(_s2_record(rate, frame, file, metrics, drift, f1_s0, threshold))

        order = corruption_order(current, random_state)
        s3_levels, selected = [], []
        for intensity in config.QUALITY_S3_INTENSITIES:
            rate = float(Fraction(intensity, 100))
            frame, info = corrupt_pay_status(current, rate, random_state, columns, order)
            if not all(check_s3(current, frame, info).values()):
                raise QualityExperimentError(f"Уровень {intensity}% не прошёл проверки S3")
            selected.append(info["selected_ids"])
            frame, file = _save_and_reload(frame, staging_data, data_output_dir,
                                           s3_file_name(variant, intensity))
            metrics, drift = evaluate_sample(loaded, reference, frame)
            s3_levels.append(_s3_record(variant, intensity, info, file, metrics, drift, f1_s0,
                                        threshold))
        if not check_nested(selected):
            raise QualityExperimentError("Отборы уровней S3 не вложены")
        main_level = next(row for row in s3_levels if row["intensity_percent"] == main_percent)
        if main_level["file"]["sha256"] != main["file"]["sha256"] or main_level["f1"] != main["f1"]:
            raise QualityExperimentError(
                f"Уровень {main_percent}% не совпадает с основным S3 по файлу или F1")

        f1_reference = _evaluate(loaded, reference)["f1"]
        reference_recorded, reference_sources = _reference_quality(training_reports_dir,
                                                                   f1_reference)
        cv, cv_sources = _cross_validation(training_reports_dir, loaded.threshold)
        main_s3 = {"variant": variant, "intensity_percent": main_percent,
                   "file": main["file"], "f1": main_level["f1"]}
        thresholds = threshold_analysis(threshold, f1_reference, cv, f1_s0, main_s3,
                                        s2_levels, s3_levels)
        analysis = psi_analysis(s3_levels, s2_levels, columns[0])
        sources = [*cv_sources, *reference_sources, *([evidently_path] if evidently else [])]
        checksums_after = {_rel(path): sha256_file(path) for path in guarded}
        if (checksums_after != checksums_before or not reference.equals(snapshots[0])
                or not current.equals(snapshots[1])):
            raise QualityExperimentError("Входные артефакты изменились во время эксперимента")

        write_table(staging / S2_CSV, S2_COLUMNS, s2_rows(s2_levels))
        write_table(staging / S3_CSV, s3_columns(columns), s3_rows(s3_levels, columns))
        plot_s2(s2_levels, f1_s0, threshold, staging / S2_FIGURE)
        plot_s3(s3_levels, columns[0], f1_s0, threshold, main_percent, staging / S3_FIGURE)
        threshold_report = {
            "schema_version": SCHEMA_VERSION,
            "f1_alert_threshold": thresholds,
            "psi_analysis": analysis,
            "thresholds_overview": thresholds_overview(loaded.threshold),
            "limitations": LIMITATIONS,
        }
        write_json(staging / THRESHOLDS_JSON, threshold_report)
        result = {
            "schema_version": SCHEMA_VERSION,
            "evidently_version": version("evidently"),
            "environment": {**environment_versions(), "evidently": version("evidently"),
                            "matplotlib": matplotlib.__version__},
            "model": {**inputs["model"], "threshold_rule": config.THRESHOLD_RULE,
                      "threshold_source": "models/model_metadata.json: threshold.value",
                      "metadata": {key: loaded.metadata.get(key)
                                   for key in ("created_at", "features", "target",
                                               "threshold")},
                      "retrained": False},
            "reference": {**inputs["reference_info"], "f1": f1_reference,
                          "f1_recorded": reference_recorded},
            "source": {"path": _rel(current_path), "sha256": checksums_before[_rel(current_path)],
                       "expected_sha256_source": "model_metadata.json: split.files.current"},
            "sources": {**inputs["sources"],
                        **{_rel(path): sha256_file(path) for path in sources}},
            "settings": {
                **monitoring_settings(),
                "random_state": random_state,
                "random_state_source": f"{DEGRADATION_REPORT}: parameters.random_state",
                "f1_definition": "F1 класса 1 при proba >= threshold из метаданных модели",
                "f1_change_definition": F1_CHANGE_DEFINITION,
                "f1_drop_definition": F1_DROP_DEFINITION,
                "f1_alert_threshold": threshold,
            },
            "baseline": baseline,
            "experiments": {
                "S2": {
                    "description": "Target Drift: доля дефолтов при одинаковом размере выборок",
                    "target_rates": list(config.QUALITY_S2_TARGET_RATES),
                    "sample_size": size,
                    "sample_size_rule": ("наибольший размер, при котором все доли достижимы "
                                         "без возвращения; класс 1 — round_half_up(доля × "
                                         "размер)"),
                    "selection": ("по random_state одна перестановка позиций каждого класса "
                                  "Current; для доли берутся начальные элементы перестановок; "
                                  "признаки и метки не изменяются, порядок строк сохранён"),
                    "levels": s2_levels,
                },
                "S3": {
                    "description": "Деградация качества: замена признаков на "
                                   f"{config.CORRUPTION_VALUE} у доли строк",
                    "variant": variant, "columns": columns, "analyzed_feature": columns[0],
                    "intensities_percent": list(config.QUALITY_S3_INTENSITIES),
                    "selection": degradation["parameters"]["selection"],
                    "selection_order_file": scenarios["scenarios"]["S3"]["selection_order_file"],
                    "nested_selection": True,
                    "main_s3_intensity_percent": main_percent,
                    "levels": s3_levels,
                },
            },
            "comparability": comparability(s3_levels, variant, degradation, evidently),
            "thresholds": thresholds,
            "psi_analysis": analysis,
            "outputs": {
                **{name: {"path": _rel(output_dir / name), "sha256": sha256_file(staging / name)}
                   for name in REPORT_NAMES if name != RESULTS_JSON},
            },
            "input_artifacts": {"sha256_before": checksums_before,
                                "sha256_after": checksums_after, "unchanged": True},
        }
        write_json(staging / RESULTS_JSON, result)
        verify_staged(staging, staging_data, result, names)
        pairs = ([(staging_data / name, data_output_dir / name) for name in names]
                 + [(staging / name, output_dir / name) for name in REPORT_NAMES])
        replace_output_set(pairs, [])
    except OSError as error:
        raise DriftOutputError(
            f"Не удалось сформировать результаты эксперимента: {error}. "
            "Ранее сохранённые результаты не изменены") from error
    finally:
        shutil.rmtree(staging_data, ignore_errors=True)
        shutil.rmtree(staging, ignore_errors=True)
    return result


LIMITATIONS = [
    "сценарии искусственные и сформированы из одной выборки Current; одна модель, одно "
    "разбиение, один random_state; доверительные интервалы F1 и PSI не рассчитываются",
    "PSI зависит от биннинга Evidently и не ограничен сверху при исчезновении значений; "
    "соответствие PSI и F1 относится только к искажению выбранного признака",
    "порог F1 обоснован для учебной демонстрации на этих данных и не является промышленным "
    "нормативом",
]


def verify_staged(staging, staging_data, result, names):
    """Комплект полон, JSON совпадает с результатом, CSV — с JSON, SHA-256 — с записанными."""
    if {path.name for path in staging.iterdir()} != set(REPORT_NAMES):
        raise DriftOutputError("Неполный комплект отчётов эксперимента")
    if {path.name for path in staging_data.iterdir()} != set(names):
        raise DriftOutputError("Неполный комплект выборок эксперимента")
    saved = read_json(staging / RESULTS_JSON, strict=True)
    if saved != to_jsonable(result):
        raise DriftOutputError(f"{RESULTS_JSON} не совпадает с результатами запуска")
    experiments = saved["experiments"]
    check_table(staging / S2_CSV, S2_COLUMNS, s2_rows(experiments["S2"]["levels"]))
    columns = experiments["S3"]["columns"]
    check_table(staging / S3_CSV, s3_columns(columns), s3_rows(experiments["S3"]["levels"],
                                                                columns))
    thresholds = read_json(staging / THRESHOLDS_JSON, strict=True)
    if (thresholds["f1_alert_threshold"] != saved["thresholds"]
            or thresholds["psi_analysis"] != saved["psi_analysis"]):
        raise DriftOutputError(f"{THRESHOLDS_JSON} не согласован с {RESULTS_JSON}")
    for name in (S2_FIGURE, S3_FIGURE):
        with open(staging / name, "rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                raise DriftOutputError(f"{name} не является PNG")
    for name, item in saved["outputs"].items():
        if sha256_file(staging / name) != item["sha256"]:
            raise DriftOutputError(f"SHA-256 {name} не совпадает с {RESULTS_JSON}")
    levels = experiments["S2"]["levels"] + experiments["S3"]["levels"]
    for level in levels:
        if sha256_file(staging_data / Path(level["file"]["path"]).name) != level["file"]["sha256"]:
            raise DriftOutputError(f"SHA-256 выборки {level['id']} не совпадает с JSON")


def _print_summary(result):
    s2, s3 = result["experiments"]["S2"], result["experiments"]["S3"]
    feature = s3["analyzed_feature"]
    print(f"Evidently {result['evidently_version']}; порог модели {result['model']['threshold']};"
          f" F1 S0 {result['baseline']['f1']:.4f}; F1 Reference {result['reference']['f1']:.4f}")
    print(f"S2, выборки по {s2['sample_size']} строк: доля | факт | PSI target | F1 | ΔF1")
    for row in s2["levels"]:
        print(f"  {row['target_rate']:.2f} | {row['actual_rate']:.4f} | {row['psi_target']:.4f} |"
              f" {row['f1']:.4f} | {row['f1_change']:+.4f}")
    print(f"S3, вариант {s3['variant']}: интенсивность | изменено строк | PSI {feature} | F1 | ΔF1")
    for row in s3["levels"]:
        print(f"  {row['intensity_percent']}% | {row['rows_actually_changed']} | "
              f"{row['psi'][feature]:.4f} | {row['f1']:.4f} | {row['f1_change']:+.4f}")
    thresholds = result["thresholds"]
    print(f"Порог алерта F1 {thresholds['threshold']}: разделяет S0 и основной S3 — "
          f"{thresholds['checks']['separates_s0_and_main_s3']}; критический PSI — "
          f"{result['psi_analysis']['critical_psi']['determined']}")
    print("Отчёты: " + ", ".join(item["path"] for item in result["outputs"].values())
          + f" и {RESULTS_JSON}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Зависимость F1 от PSI: эксперименты S2 и S3")
    parser.add_argument("--processed-dir", default=config.PROCESSED_DIR, type=Path)
    parser.add_argument("--models-dir", default=config.MODELS_DIR, type=Path)
    parser.add_argument("--drift-reports-dir", default=config.DRIFT_REPORTS_DIR, type=Path)
    parser.add_argument("--evidently-dir", default=config.EVIDENTLY_REPORTS_DIR, type=Path,
                        help="отчёт src.monitor_drift для сверки PSI (необязателен)")
    parser.add_argument("--training-reports-dir", default=config.REPORTS_DIR, type=Path,
                        help="отчёты src.train: кросс-валидация и метрики Reference")
    parser.add_argument("--data-output-dir", default=config.QUALITY_DATA_DIR, type=Path)
    parser.add_argument("--output-dir", default=config.QUALITY_REPORTS_DIR, type=Path)
    args = parser.parse_args(argv)
    try:
        result = run(args.processed_dir, args.models_dir, args.drift_reports_dir,
                     args.evidently_dir, args.training_reports_dir, args.data_output_dir,
                     args.output_dir)
    except (FileNotFoundError, DataValidationError, FeatureValidationError, DriftParameterError,
            MonitoringInputError, QualityExperimentError, DriftOutputError) as error:
        print(f"Ошибка эксперимента: {error}", file=sys.stderr)
        return 1
    _print_summary(result)
    if not result["thresholds"]["checks"]["separates_s0_and_main_s3"]:
        print(f"Ошибка: порог F1 {result['thresholds']['threshold']} не разделяет S0 и "
              "основной S3; выберите порог заново", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
