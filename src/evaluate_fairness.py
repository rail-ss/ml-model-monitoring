"""Оценка справедливости прогнозов по SEX: python -m src.evaluate_fairness.

Reference и сценарии S0–S3 оцениваются одной сохранённой моделью CatBoost с порогом
из её метаданных. SEX используется только для группировки (1 — мужчины, 2 — женщины)
и в модель не передаётся. Группы сравниваются в фиксированном порядке: женщины
относительно мужчин.

Положительный класс для ошибок классификации (TPR, FPR) — 1, дефолт. Условно
благоприятный прогноз для Selection Rate, DPD и DI — 0, отсутствие дефолта; он не
является решением об одобрении кредита. Показатель с нулевым знаменателем не
определён: в JSON — null с причиной, в CSV — пустая ячейка.

Пути, контрольные суммы, параметры и F1 сценариев берутся из отчётов
src.generate_drift и проверяются так же, как в src.monitor_drift. CSV, JSON и PNG
формируются во временном каталоге, сверяются между собой и только затем заменяют
прежний комплект.
"""

import argparse
import csv
import math
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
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
from src.drift import f1_drop, meets_min_drop  # noqa: E402
from src.generate_drift import DriftOutputError, replace_output_set  # noqa: E402
from src.modeling import FeatureValidationError, load_model  # noqa: E402
from src.monitor_drift import (  # noqa: E402
    DEGRADATION_REPORT,
    MAIN_SCENARIOS,
    SCENARIOS_REPORT,
    MonitoringInputError,
    collect_inputs,
)

SCHEMA_VERSION = 1
REFERENCE_ID = "Reference"
SAMPLES = (REFERENCE_ID, *MAIN_SCENARIOS)
GROUP_FILE_NAME = "group_metrics.csv"
SUMMARY_FILE_NAME = "fairness_summary.csv"
FIGURE_FILE_NAME = "fairness_comparison.png"
REPORT_FILE_NAME = "fairness_report.json"
# JSON с результатами переносится последним.
OUTPUT_NAMES = (GROUP_FILE_NAME, SUMMARY_FILE_NAME, FIGURE_FILE_NAME, REPORT_FILE_NAME)
STAGING_PREFIX = ".fairness-staging-"
CSV_MISSING = ""  # неопределённый показатель в CSV — пустая ячейка

GROUP_RATES = ("actual_default_rate", "predicted_default_rate", "selection_rate", "tpr", "fpr")
FAIRNESS_METRICS = ("dpd", "di", "tpr_difference", "fpr_difference")
GROUP_COLUMNS = ["sample", "group", "sex", "support", "actual_defaults", "predicted_defaults",
                 "predicted_non_defaults", "tp", "fn", "fp", "tn", *GROUP_RATES,
                 "undefined_reasons"]
SUMMARY_COLUMNS = ["sample", "f1", "support_men", "support_women", *FAIRNESS_METRICS,
                   "di_interpretation", "undefined_reasons"]

DI_INTERPRETATIONS = {
    "unfavorable_to_women": "DI < 0.8: существенное различие не в пользу женщин",
    "within_range": "0.8 <= DI <= 1.25: в пределах выбранного эвристического ориентира",
    "unfavorable_to_men": "DI > 1.25: существенное различие не в пользу мужчин",
}
EMPTY_GROUP = "группа отсутствует в выборке: Support = 0"

# Оформление рисунка: один ряд на панель, приглушённые оси и сетка.
SERIES_COLOR = "#2a78d6"
TEXT_COLOR = "#0b0b0b"
MUTED_COLOR = "#52514e"
GRID_COLOR = "#e4e3df"


class FairnessInputError(ValueError):
    """Метки, прогнозы или значения SEX некорректны."""


class FairnessResultError(RuntimeError):
    """Групповые показатели не согласованы с выборкой, моделью или отчётами сценариев."""


def _rel(path):
    return relative_path(path, config.PROJECT_ROOT)


# --- Групповые показатели и метрики Fairness ------------------------------------------------


def _codes(values, name, allowed):
    """Целочисленные коды без пропусков из множества allowed; ошибки не исправляются."""
    array = np.asarray(values, dtype=object).ravel()
    invalid = []
    for value in array:
        if isinstance(value, (bool, np.bool_)):
            invalid.append(value)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            invalid.append(value)
            continue
        if math.isnan(number) or number not in allowed:
            invalid.append(value)
    if invalid:
        shown = sorted({repr(value) for value in invalid})[:5]
        raise FairnessInputError(
            f"{name}: {len(invalid)} пропущенных или недопустимых значений {shown}; "
            f"допустимы {sorted(allowed)}"
        )
    return array.astype("float64").astype("int64")


def group_metrics(y_true, y_pred, sex):
    """Support, доли дефолтов, Selection Rate, TPR, FPR и матрица ошибок каждой группы SEX."""
    y_true = _codes(y_true, "Фактические метки", {config.NEGATIVE_CLASS, config.POSITIVE_CLASS})
    y_pred = _codes(y_pred, "Прогнозы", {config.NEGATIVE_CLASS, config.POSITIVE_CLASS})
    sex = _codes(sex, config.SEX_COLUMN,
                 {group["sex"] for group in config.FAIRNESS_GROUPS.values()})
    if not len(y_true) == len(y_pred) == len(sex):
        raise FairnessInputError("Метки, прогнозы и SEX имеют разную длину")
    if len(sex) == 0:
        raise FairnessInputError("Выборка не содержит наблюдений")
    positive, favorable = config.POSITIVE_CLASS, config.FAVORABLE_PREDICTION
    groups = {}
    for key, group in config.FAIRNESS_GROUPS.items():
        mask = sex == group["sex"]
        actual, predicted = y_true[mask], y_pred[mask]
        tp = int(np.sum((actual == positive) & (predicted == positive)))
        fn = int(np.sum((actual == positive) & (predicted != positive)))
        fp = int(np.sum((actual != positive) & (predicted == positive)))
        tn = int(np.sum((actual != positive) & (predicted != positive)))
        support = int(mask.sum())
        reasons = {}

        def rate(name, numerator, denominator, reason, reasons=reasons, support=support):
            if denominator == 0:
                reasons[name] = reason if support else EMPTY_GROUP
                return None
            return numerator / denominator

        groups[key] = {
            "sex": group["sex"],
            "label": group["label"],
            "support": support,
            "actual_defaults": tp + fn,
            "predicted_defaults": tp + fp,
            "predicted_non_defaults": int(np.sum(predicted == favorable)),
            "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
            "actual_default_rate": rate("actual_default_rate", tp + fn, support, EMPTY_GROUP),
            "predicted_default_rate": rate("predicted_default_rate", tp + fp, support,
                                           EMPTY_GROUP),
            "selection_rate": rate("selection_rate", int(np.sum(predicted == favorable)),
                                   support, EMPTY_GROUP),
            "tpr": rate("tpr", tp, tp + fn, "в группе нет фактических дефолтов: TP + FN = 0"),
            "fpr": rate("fpr", fp, fp + tn,
                        "в группе нет фактических недефолтов: FP + TN = 0"),
            "undefined_reasons": reasons,
        }
    return groups


def interpret_di(di):
    """Правило четырёх пятых; границы 0.8 и 1.25 входят в допустимый диапазон.

    Сравнение выполняется в рациональных числах: границы — точные 4/5 и 5/4, DI может быть
    передан точной дробью Fraction, тогда погрешность float на границах не возникает.
    """
    if di is None:
        return None
    di = Fraction(di)
    lower, upper = (Fraction(str(bound)) for bound in config.DI_RANGE)
    if di < lower:
        return "unfavorable_to_women"
    if di > upper:
        return "unfavorable_to_men"
    return "within_range"


def fairness_metrics(groups):
    """DPD, DI, TPR Difference и FPR Difference: женщины относительно мужчин, со знаком."""
    compared = groups[config.FAIRNESS_COMPARED_GROUP]
    base = groups[config.FAIRNESS_BASE_GROUP]
    reasons = {}

    def undefined(metric):
        parts = [f"{group['label']}: {group['undefined_reasons'][metric]}"
                 for group in (compared, base) if group[metric] is None]
        return f"не определён {metric} ({'; '.join(parts)})"

    def difference(name, metric):
        if compared[metric] is None or base[metric] is None:
            reasons[name] = undefined(metric)
            return None
        return compared[metric] - base[metric]

    dpd = difference("dpd", "selection_rate")
    if compared["selection_rate"] is None or base["selection_rate"] is None:
        reasons["di"] = undefined("selection_rate")
        di = None
    elif base["selection_rate"] == 0:
        reasons["di"] = f"Selection Rate группы «{base['label']}» равен 0: знаменатель DI равен нулю"
        di = None
    else:
        di = compared["selection_rate"] / base["selection_rate"]
    # Категория DI — по целочисленным счётчикам: (A / B) / (C / D) = A·D / (B·C).
    exact_di = None if di is None else Fraction(
        compared["predicted_non_defaults"] * base["support"],
        compared["support"] * base["predicted_non_defaults"])
    return {
        "dpd": dpd,
        "di": di,
        "di_interpretation": interpret_di(exact_di),
        "tpr_difference": difference("tpr_difference", "tpr"),
        "fpr_difference": difference("fpr_difference", "fpr"),
        "undefined_reasons": reasons,
    }


def check_group_consistency(groups, y_true, y_pred):
    """Сумма групп равна выборке, матрица ошибок — Support, SR + PDR = 1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    problems = []
    if sum(group["support"] for group in groups.values()) != len(y_true):
        problems.append("сумма Support групп не равна размеру выборки")
    if sum(group["actual_defaults"] for group in groups.values()) != int(y_true.sum()):
        problems.append("сумма фактических дефолтов групп не равна числу дефолтов выборки")
    if sum(group["predicted_defaults"] for group in groups.values()) != int(y_pred.sum()):
        problems.append("сумма прогнозируемых дефолтов групп не равна числу прогнозов класса 1")
    for group in groups.values():
        if sum(group["confusion_matrix"].values()) != group["support"]:
            problems.append(f"{group['label']}: сумма матрицы ошибок не равна Support")
        if group["support"] and not math.isclose(
                group["selection_rate"] + group["predicted_default_rate"], 1.0,
                rel_tol=0, abs_tol=1e-12):
            problems.append(f"{group['label']}: Selection Rate + Predicted Default Rate != 1")
    if problems:
        raise FairnessResultError("Групповые показатели не согласованы: " + "; ".join(problems))


def evaluate_frame(frame, loaded):
    """Прогнозы модели с порогом из метаданных, групповые показатели и метрики Fairness."""
    if config.SEX_COLUMN in loaded.features:
        raise FeatureValidationError("SEX не должен быть входным признаком модели")
    missing = [c for c in (config.SEX_COLUMN, config.TARGET_COLUMN) if c not in frame.columns]
    if missing:
        raise FairnessInputError(f"В выборке нет столбцов {missing}")
    if frame.empty:
        raise FairnessInputError("Выборка не содержит наблюдений")
    # SEX и метки проверяются до прогноза; в модель передаются только loaded.features.
    sex = _codes(frame[config.SEX_COLUMN], config.SEX_COLUMN,
                 {group["sex"] for group in config.FAIRNESS_GROUPS.values()})
    y_true = _codes(frame[config.TARGET_COLUMN], config.TARGET_COLUMN,
                    {config.NEGATIVE_CLASS, config.POSITIVE_CLASS})
    y_pred = loaded.predict(frame)
    groups = group_metrics(y_true, y_pred, sex)
    check_group_consistency(groups, y_true, y_pred)
    matrix = {key: sum(group["confusion_matrix"][key] for group in groups.values())
              for key in ("tp", "fn", "fp", "tn")}
    return {
        "rows": int(len(frame)),
        "actual_defaults": int(y_true.sum()),
        "predicted_defaults": int(y_pred.sum()),
        "f1": float(f1_score(y_true, y_pred, pos_label=config.POSITIVE_CLASS, zero_division=0)),
        "confusion_matrix": matrix,
        "groups": groups,
        "fairness": fairness_metrics(groups),
    }


# --- Описание расчёта -----------------------------------------------------------------------


def fairness_settings(threshold):
    base = config.FAIRNESS_GROUPS[config.FAIRNESS_BASE_GROUP]["label"]
    compared = config.FAIRNESS_GROUPS[config.FAIRNESS_COMPARED_GROUP]["label"]
    lower, upper = config.DI_RANGE
    return {
        "protected_attribute": config.SEX_COLUMN,
        "attribute_usage": "только группировка при оценке; во входные признаки модели не входит",
        "groups": config.FAIRNESS_GROUPS,
        "comparison_order": f"{compared} относительно групп «{base}»",
        "compared_group": config.FAIRNESS_COMPARED_GROUP,
        "base_group": config.FAIRNESS_BASE_GROUP,
        "positive_class": {"value": config.POSITIVE_CLASS, "meaning": "дефолт",
                           "used_for": ["TP", "FN", "FP", "TN", "TPR", "FPR"]},
        "favorable_prediction": {
            "value": config.FAVORABLE_PREDICTION, "meaning": "прогноз отсутствия дефолта",
            "used_for": ["Selection Rate", "DPD", "DI"],
            "note": "условно благоприятный прогноз, а не решение об одобрении кредита",
        },
        "threshold": threshold,
        "threshold_rule": config.THRESHOLD_RULE,
        "formulas": {
            "support": "число наблюдений группы",
            "actual_default_rate": "(TP + FN) / Support",
            "predicted_default_rate": "(TP + FP) / Support",
            "selection_rate": "число прогнозов класса 0 / Support",
            "tpr": "TP / (TP + FN)",
            "fpr": "FP / (FP + TN)",
            "dpd": "Selection Rate женщин - Selection Rate мужчин",
            "di": "Selection Rate женщин / Selection Rate мужчин",
            "tpr_difference": "TPR женщин - TPR мужчин",
            "fpr_difference": "FPR женщин - FPR мужчин",
        },
        "no_difference_reference": {"dpd": 0.0, "tpr_difference": 0.0, "fpr_difference": 0.0,
                                    "di": 1.0},
        "di_rule": {
            "name": "правило четырёх пятых",
            "range": [lower, upper],
            "bounds_inclusive": True,
            "exact_comparison": ("категория определяется по целочисленным счётчикам групп в "
                                 "рациональных числах: DI = A·D / (B·C), где A и B — прогнозы "
                                 "класса 0 и Support женщин, C и D — мужчин"),
            "interpretations": DI_INTERPRETATIONS,
            "note": ("эвристический аналитический ориентир, а не юридический критерий "
                     "и не доказательство справедливости или дискриминации"),
        },
        "undefined_values": {
            "rule": "при нулевом знаменателе показатель не определён; зависимые разности "
                    "и отношения также не определены",
            "json": "null, причина — в undefined_reasons",
            "csv": "пустая ячейка, причина — в столбце undefined_reasons",
        },
        "required_values": None,
    }


INTERPRETATION_NOTES = [
    "Различия групповых показателей описывают прогнозы модели на конкретных выборках и не "
    "доказывают причинно-следственной связи или дискриминации.",
    "Исключение SEX из входных признаков не гарантирует справедливости: другие признаки "
    "могут быть связаны с полом.",
    "DI и DPD сравнивают только доли прогнозов класса 0 и не учитывают различий в фактических "
    "долях дефолтов; TPR и FPR Difference оценивают различия ошибок.",
    "Сценарии S0–S3 искусственные; S0–S3 сформированы из одной Current и не являются "
    "независимыми выборками.",
    "Обязательные значения метрик Fairness не устанавливаются.",
]


# --- Сохранение результатов -----------------------------------------------------------------


def _cell(value):
    if value is None:
        return CSV_MISSING
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _reasons_text(reasons):
    return "; ".join(f"{name}: {reason}" for name, reason in reasons.items())


def table_rows(samples):
    """Строки group_metrics.csv и fairness_summary.csv из записей выборок."""
    group_rows, summary_rows = [], []
    for sample_id, record in samples.items():
        for key, group in record["groups"].items():
            group_rows.append({
                "sample": sample_id, "group": key, "sex": group["sex"],
                "support": group["support"], "actual_defaults": group["actual_defaults"],
                "predicted_defaults": group["predicted_defaults"],
                "predicted_non_defaults": group["predicted_non_defaults"],
                **group["confusion_matrix"],
                **{name: group[name] for name in GROUP_RATES},
                "undefined_reasons": _reasons_text(group["undefined_reasons"]),
            })
        fairness = record["fairness"]
        summary_rows.append({
            "sample": sample_id, "f1": record["model_quality"]["f1"],
            "support_men": record["groups"]["men"]["support"],
            "support_women": record["groups"]["women"]["support"],
            **{name: fairness[name] for name in FAIRNESS_METRICS},
            "di_interpretation": fairness["di_interpretation"],
            "undefined_reasons": _reasons_text(fairness["undefined_reasons"]),
        })
    return group_rows, summary_rows


def write_table(path, columns, rows):
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row[column]) for column in columns])


def _read_table(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


PANELS = (
    ("dpd", "Demographic Parity Difference", "Selection Rate: женщины − мужчины"),
    ("di", "Disparate Impact", "Selection Rate: женщины / мужчины"),
    ("tpr_difference", "TPR Difference", "TPR: женщины − мужчины"),
    ("fpr_difference", "FPR Difference", "FPR: женщины − мужчины"),
)


def plot_comparison(samples, path):
    """Четыре панели: DPD, DI с ориентирами 0.8, 1.0 и 1.25, TPR и FPR Difference."""
    ids = list(samples)
    x = np.arange(len(ids))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, (key, title, ylabel) in zip(axes.flat, PANELS):
        values = [samples[sample_id]["fairness"][key] for sample_id in ids]
        defined = [i for i, value in enumerate(values) if value is not None]
        ax.bar(x[defined], [values[i] for i in defined], width=0.55, color=SERIES_COLOR,
               zorder=3)
        if key == "di":
            lower, upper = config.DI_RANGE
            top = max([upper, *(values[i] for i in defined)]) * 1.3
            ax.set_ylim(0, top)
            ax.axhline(1.0, color=TEXT_COLOR, linewidth=1, linestyle=":", zorder=4,
                       label="1.0 — равенство Selection Rate")
            for bound in (lower, upper):
                ax.axhline(bound, color=MUTED_COLOR, linewidth=1.2, linestyle="--", zorder=4,
                           label=f"{lower} и {upper} — правило четырёх пятых"
                           if bound == lower else None)
            text, offset, legend = "{:.4f}", 0.02 * top, {"loc": "upper center", "ncol": 2}
        else:
            limit = max([0.01, *(abs(values[i]) for i in defined)]) * 1.4
            ax.set_ylim(-limit, limit)
            ax.axhline(0.0, color=TEXT_COLOR, linewidth=1, zorder=4,
                       label="0 — ориентир отсутствия различий")
            text, offset, legend = "{:+.4f}", 0.04 * limit, {"loc": "lower right"}
        for i, value in enumerate(values):
            if value is None:
                ax.text(x[i], offset, "н/д", ha="center", va="bottom", color=MUTED_COLOR,
                        fontsize=9)
            else:
                shift = offset if value >= 0 else -offset
                ax.text(x[i], value + shift, text.format(value), ha="center",
                        va="bottom" if value >= 0 else "top", color=TEXT_COLOR, fontsize=9)
        ax.set_title(title, color=TEXT_COLOR, fontsize=11)
        ax.set_ylabel(ylabel, color=MUTED_COLOR, fontsize=9)
        ax.set_xticks(x, ids)
        ax.tick_params(colors=MUTED_COLOR, labelsize=9)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID_COLOR)
        ax.legend(**legend, fontsize=8, frameon=False, labelcolor=MUTED_COLOR)
    fig.suptitle("Fairness по SEX: женщины относительно мужчин, Reference и сценарии S0–S3",
                 color=TEXT_COLOR, fontsize=12)
    fig.supxlabel(
        "Selection Rate — доля прогнозов класса 0 (нет дефолта); DPD — разность Selection Rate "
        "женщин и мужчин; DI — отношение Selection Rate женщин к Selection Rate мужчин.\n"
        "TPR и FPR — положительный класс 1 (дефолт). н/д — показатель не определён.",
        color=MUTED_COLOR, fontsize=8)
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


def check_output_paths(output_dir):
    output_dir = Path(output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        raise DriftOutputError(f"Выходной путь {output_dir} не является каталогом")
    for name in OUTPUT_NAMES:
        target = output_dir / name
        if target.is_symlink():
            raise DriftOutputError(
                f"Выходной файл {target} является символьной ссылкой; укажите другой каталог")
        if target.is_dir():
            raise DriftOutputError(f"Выходной путь {target} является каталогом")


def _numbers_match(cell, value):
    if value is None:
        return cell == CSV_MISSING
    if isinstance(value, float):
        return cell != CSV_MISSING and float(cell) == value
    return cell == str(value)


def verify_staged(staging, result):
    """Комплект полон, JSON совпадает с результатом, CSV — с JSON, PNG непуст."""
    names = {path.name for path in staging.iterdir()}
    if names != set(OUTPUT_NAMES):
        raise DriftOutputError(f"Неполный комплект Fairness: {sorted(names ^ set(OUTPUT_NAMES))}")
    saved = read_json(staging / REPORT_FILE_NAME, strict=True)
    if saved != to_jsonable(result):
        raise DriftOutputError(f"{REPORT_FILE_NAME} не совпадает с результатами запуска")
    if list(saved["samples"]) != list(SAMPLES):
        raise DriftOutputError(f"Результаты содержат выборки {list(saved['samples'])}")
    group_rows, summary_rows = table_rows(saved["samples"])
    for name, columns, rows in ((GROUP_FILE_NAME, GROUP_COLUMNS, group_rows),
                                (SUMMARY_FILE_NAME, SUMMARY_COLUMNS, summary_rows)):
        table = _read_table(staging / name)
        if table[0] != columns or len(table) - 1 != len(rows) or not all(
                len(line) == len(columns) for line in table[1:]) or not all(
                _numbers_match(cell, row[column])
                for line, row in zip(table[1:], rows) for cell, column in zip(line, columns)):
            raise DriftOutputError(f"{name} не согласован с {REPORT_FILE_NAME}")
    with open(staging / FIGURE_FILE_NAME, "rb") as stream:
        if stream.read(8) != b"\x89PNG\r\n\x1a\n":
            raise DriftOutputError(f"{FIGURE_FILE_NAME} не является PNG")
    for name, item in saved["outputs"].items():
        if sha256_file(staging / name) != item["sha256"]:
            raise DriftOutputError(f"SHA-256 {name} не совпадает с {REPORT_FILE_NAME}")


# --- Запуск ---------------------------------------------------------------------------------


def _check_scenario_quality(name, evaluation, metrics):
    """Прогнозы совпадают с F1 и матрицей ошибок, записанными src.generate_drift."""
    recorded = {key: metrics["confusion_matrix"][key] for key in ("tp", "fn", "fp", "tn")}
    if recorded != evaluation["confusion_matrix"] or not math.isclose(
            metrics["f1"], evaluation["f1"], rel_tol=0, abs_tol=1e-12):
        raise FairnessResultError(
            f"{name}: прогнозы модели не совпадают с F1 и матрицей ошибок из {SCENARIOS_REPORT} "
            f"({evaluation['confusion_matrix']}, F1 {evaluation['f1']} против {recorded}, "
            f"F1 {metrics['f1']})"
        )


def _check_main_s3_degradation(degradation, f1_s0, f1_s3):
    """Основной S3 снижает F1 относительно S0 не менее min_f1_drop из эксперимента."""
    try:
        main, min_drop = degradation["main_s3"], degradation["min_f1_drop"]
        recorded_drop, recorded_meets = main["f1_drop"], main["meets_min_f1_drop"]
    except (KeyError, TypeError) as error:
        raise MonitoringInputError(
            f"{DEGRADATION_REPORT}: нет {error}; повторите python -m src.generate_drift"
        ) from error
    if isinstance(min_drop, bool) or not isinstance(min_drop, (int, float)) or min_drop <= 0:
        raise MonitoringInputError(
            f"{DEGRADATION_REPORT}: min_f1_drop {min_drop!r} должен быть положительным числом")
    drop = f1_drop(f1_s0, f1_s3)
    meets = meets_min_drop(drop, min_drop)
    if (isinstance(recorded_drop, bool) or not isinstance(recorded_drop, (int, float))
            or not math.isclose(recorded_drop, drop, rel_tol=0, abs_tol=1e-12)
            or recorded_meets is not meets):
        raise FairnessResultError(
            f"{DEGRADATION_REPORT}: main_s3 противоречит прогнозам модели: F1(S0) - F1(S3) = "
            f"{drop!r}, условие снижения не менее {min_drop!r} — {meets}; записано f1_drop "
            f"{recorded_drop!r}, meets_min_f1_drop {recorded_meets!r}"
        )
    if not meets:
        raise MonitoringInputError(
            f"Основной S3 не подтверждает снижение F1: F1(S0) - F1(S3) = {drop:.4f} меньше "
            f"min_f1_drop {min_drop} из {DEGRADATION_REPORT} (вариант {main['variant']}, "
            f"corruption_rate {main['corruption_rate']}). Для оценки Fairness нужен S3 "
            "с подтверждённым снижением F1: сформируйте сценарии python -m src.generate_drift "
            "с параметрами эксперимента деградации"
        )
    return {"min_f1_drop": min_drop, "meets_min_f1_drop": meets}


def _sample_record(plan, evaluation):
    record = {key: plan[key] for key in ("type", "description", "parameters",
                                         "changed_features")}
    if "experiment" in plan:
        record["experiment"] = plan["experiment"]
    record["file"] = plan["file"]
    record["model_quality"] = {**plan["model_quality"], "matches_model_predictions": True}
    return {**record, **evaluation}


def run(processed_dir=config.PROCESSED_DIR, models_dir=config.MODELS_DIR,
        drift_reports_dir=config.DRIFT_REPORTS_DIR, output_dir=config.FAIRNESS_REPORTS_DIR):
    inputs = collect_inputs(processed_dir, models_dir, drift_reports_dir)
    output_dir = Path(output_dir)
    check_output_paths(output_dir)
    checksums_before = {_rel(path): sha256_file(path) for path in inputs["guarded"]}
    loaded = load_model(models_dir)
    if loaded.threshold != inputs["model"]["threshold"]:
        raise FairnessResultError("Порог загруженной модели не совпадает с метаданными")
    scenarios = read_json(Path(drift_reports_dir) / SCENARIOS_REPORT, strict=True)
    degradation = read_json(Path(drift_reports_dir) / DEGRADATION_REPORT, strict=True)
    plans = {plan["id"]: plan for plan in inputs["plans"] if plan["kind"] == "scenario"}

    reference = inputs["reference"]
    reference_snapshot = reference.copy(deep=True)
    evaluation = evaluate_frame(reference, loaded)
    samples = {REFERENCE_ID: {
        "type": "reference", "description": "эталонная выборка без изменений",
        "parameters": {}, "changed_features": [],
        "file": {key: inputs["reference_info"][key] for key in ("path", "sha256")},
        "model_quality": {"f1": evaluation["f1"],
                          "source": "рассчитан по прогнозам сохранённой модели при пороге "
                                    "из её метаданных"},
        **evaluation,
    }}
    for name in MAIN_SCENARIOS:
        plan = plans[name]
        frame = load_split(plan["path"])
        if len(frame) != plan["rows"]:
            raise MonitoringInputError(
                f"{plan['file']['path']}: {len(frame)} строк, в отчёте {plan['rows']}")
        evaluation = evaluate_frame(frame, loaded)
        _check_scenario_quality(name, evaluation, scenarios["scenarios"][name]["metrics"])
        samples[name] = _sample_record(plan, evaluation)
    # До записи отчётов: основной S3 должен давать подтверждённое снижение F1.
    samples["S3"]["model_quality"].update(_check_main_s3_degradation(
        degradation, samples["S0"]["f1"], samples["S3"]["f1"]))

    checksums_after = {_rel(path): sha256_file(path) for path in inputs["guarded"]}
    if checksums_after != checksums_before or not reference.equals(reference_snapshot):
        raise MonitoringInputError("Входные артефакты изменились во время оценки Fairness")

    output_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=output_dir))
    try:
        group_rows, summary_rows = table_rows(samples)
        write_table(staging / GROUP_FILE_NAME, GROUP_COLUMNS, group_rows)
        write_table(staging / SUMMARY_FILE_NAME, SUMMARY_COLUMNS, summary_rows)
        plot_comparison(samples, staging / FIGURE_FILE_NAME)
        result = {
            "schema_version": SCHEMA_VERSION,
            "environment": {**environment_versions(),
                            "matplotlib": matplotlib.__version__},
            "settings": fairness_settings(loaded.threshold),
            "model": {**inputs["model"], "threshold_rule": config.THRESHOLD_RULE,
                      "features": list(loaded.features),
                      "sex_in_model_features": config.SEX_COLUMN in loaded.features,
                      "retrained": False},
            "sources": inputs["sources"],
            "samples_order": list(SAMPLES),
            "samples": samples,
            "interpretation_notes": INTERPRETATION_NOTES,
            "outputs": {
                name: {"path": _rel(output_dir / name), "sha256": sha256_file(staging / name)}
                for name in OUTPUT_NAMES if name != REPORT_FILE_NAME
            },
            "input_artifacts": {"sha256_before": checksums_before,
                                "sha256_after": checksums_after, "unchanged": True},
        }
        write_json(staging / REPORT_FILE_NAME, result)
        verify_staged(staging, result)
        replace_output_set([(staging / name, output_dir / name) for name in OUTPUT_NAMES], [])
    except OSError as error:
        raise DriftOutputError(
            f"Не удалось сформировать отчёты Fairness: {error}. "
            "Ранее сохранённые отчёты не изменены"
        ) from error
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return result


def _fmt(value, pattern):
    return "н/д" if value is None else pattern.format(value)


def _print_summary(result):
    print(f"Порог модели: {result['model']['threshold']} ({result['model']['threshold_rule']}); "
          "сравнение: женщины относительно мужчин")
    print("Выборка | F1 | Support М | Support Ж | DPD | DI | TPR Diff | FPR Diff | DI-ориентир")
    for name, record in result["samples"].items():
        fairness, groups = record["fairness"], record["groups"]
        print(f"{name} | {record['model_quality']['f1']:.4f} | {groups['men']['support']} | "
              f"{groups['women']['support']} | {_fmt(fairness['dpd'], '{:+.4f}')} | "
              f"{_fmt(fairness['di'], '{:.4f}')} | {_fmt(fairness['tpr_difference'], '{:+.4f}')}"
              f" | {_fmt(fairness['fpr_difference'], '{:+.4f}')} | "
              f"{fairness['di_interpretation'] or 'н/д'}")
    print("Отчёты: " + ", ".join(item["path"] for item in result["outputs"].values())
          + f" и {REPORT_FILE_NAME}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Оценка справедливости прогнозов по SEX на Reference и сценариях S0–S3")
    parser.add_argument("--processed-dir", default=config.PROCESSED_DIR, type=Path,
                        help="каталог с reference.csv (по умолчанию data/processed)")
    parser.add_argument("--models-dir", default=config.MODELS_DIR, type=Path)
    parser.add_argument("--drift-reports-dir", default=config.DRIFT_REPORTS_DIR, type=Path,
                        help="каталог отчётов src.generate_drift (по умолчанию reports/drift)")
    parser.add_argument("--output-dir", default=config.FAIRNESS_REPORTS_DIR, type=Path,
                        help="каталог отчётов Fairness (по умолчанию reports/fairness)")
    args = parser.parse_args(argv)
    try:
        result = run(args.processed_dir, args.models_dir, args.drift_reports_dir, args.output_dir)
    except (FileNotFoundError, DataValidationError, FeatureValidationError, MonitoringInputError,
            FairnessInputError, FairnessResultError, DriftOutputError) as error:
        print(f"Ошибка оценки Fairness: {error}", file=sys.stderr)
        return 1
    _print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
