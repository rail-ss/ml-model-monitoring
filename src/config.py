"""Константы проекта: пути, схема датасета, правила предобработки и параметры модели."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATASET_INFO = {
    "name": "Default of Credit Card Clients",
    "author": "I-Cheng Yeh",
    "official_source": "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
    "download_url": (
        "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
    ),
    "license": "CC BY 4.0",
    "file_name": RAW_DATA_PATH.name,
}

RAW_SHEET_NAME = "Data"
# Первая строка листа содержит коды X1..X23 и Y, вторая — имена столбцов.
RAW_CODE_ROW = ["X" + str(i) for i in range(1, 24)] + ["Y"]
RAW_HEADER_ROW = 1

ID_COLUMN = "ID"
SEX_COLUMN = "SEX"
RAW_TARGET_COLUMN = "default payment next month"
TARGET_COLUMN = "target"
POSITIVE_CLASS = 1
NEGATIVE_CLASS = 0

PAY_STATUS_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMOUNT_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMOUNT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]

SOURCE_FEATURES = [
    "LIMIT_BAL",
    SEX_COLUMN,
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *PAY_STATUS_COLUMNS,
    *BILL_AMOUNT_COLUMNS,
    *PAY_AMOUNT_COLUMNS,
]
RAW_COLUMNS = [ID_COLUMN, *SOURCE_FEATURES, RAW_TARGET_COLUMN]
PROCESSED_COLUMNS = [ID_COLUMN, *SOURCE_FEATURES, TARGET_COLUMN]

# Допустимые значения исходного файла. Значения вне диапазонов считаются ошибкой.
ALLOWED_VALUES = {
    SEX_COLUMN: {1, 2},
    "EDUCATION": {0, 1, 2, 3, 4, 5, 6},
    "MARRIAGE": {0, 1, 2, 3},
    RAW_TARGET_COLUMN: {NEGATIVE_CLASS, POSITIVE_CLASS},
    **{column: set(range(-2, 9)) for column in PAY_STATUS_COLUMNS},
}

CATEGORY_MAPPING = {
    "EDUCATION": {0: 4, 5: 4, 6: 4},
    "MARRIAGE": {0: 3},
}

CATEGORICAL_FEATURES = ["EDUCATION", "MARRIAGE"]
EXCLUDED_FROM_FEATURES = [ID_COLUMN, SEX_COLUMN, TARGET_COLUMN]
MODEL_FEATURES = [c for c in SOURCE_FEATURES if c not in EXCLUDED_FROM_FEATURES]
NUMERIC_FEATURES = [c for c in MODEL_FEATURES if c not in CATEGORICAL_FEATURES]

RANDOM_STATE = 42
SPLIT_SHARES = {"train": 0.6, "reference": 0.2, "current": 0.2}
SPLIT_NAMES = ["train", "reference", "current"]
GROUPING_RULE = (
    "группа — строки с идентичным набором всех входных признаков модели "
    "(без ID, SEX и target); страта группы — 0 или 1 при едином классе, 2 при разных"
)
SPLIT_METHOD = (
    "train_test_split по группам со стратификацией по страте группы: "
    "60% групп в Train, оставшиеся 40% поровну в Reference и Current"
)
CV_METHOD = "StratifiedKFold(shuffle=True) по группам со стратификацией по страте группы"
CV_FOLDS = 5
DEFAULT_THRESHOLD = 0.5
THRESHOLD_RULE = "proba >= threshold"

CATBOOST_PARAMS = {
    "loss_function": "Logloss",
    "iterations": 500,
    "depth": 6,
    "learning_rate": 0.05,
    "l2_leaf_reg": 3.0,
    "auto_class_weights": "Balanced",
    "random_seed": RANDOM_STATE,
    "task_type": "CPU",
    "thread_count": 2,
    "allow_writing_files": False,
    "verbose": False,
}

MODEL_FILE_NAME = "catboost_model.cbm"
METADATA_FILE_NAME = "model_metadata.json"

# Сценарии дрейфа: формируются из Current, Reference не изменяется.
DRIFT_DATA_DIR = PROCESSED_DIR / "drift"
DRIFT_REPORTS_DIR = REPORTS_DIR / "drift"
DEFAULT_AGE_SHIFT = 5
DEFAULT_TARGET_RATE = 0.40
DEFAULT_CORRUPTION_RATE = 0.50
# Допустимый возраст после сдвига; значения вне диапазона отклоняются, а не обрезаются.
AGE_VALID_RANGE = (18, 120)
RANDOM_STATE_MAX = 2**32 - 1
CORRUPTION_VALUE = 0
CORRUPTION_LEVELS = {"E0": 0.0, "E1": 0.25, "E2": 0.5, "E3": 0.75, "E4": 1.0}
# Варианты искажения: сначала только PAY_0, расширение — только если PAY_0
# ни на одном уровне не даёт снижения F1 на MIN_F1_DROP.
CORRUPTION_VARIANTS = {"pay0": ["PAY_0"], "pay_all": PAY_STATUS_COLUMNS}
MIN_F1_DROP = 0.03

# Мониторинг дрейфа Evidently: единые технические пороги обнаружения для всех сравнений.
# Это пороги обнаружения изменений распределений, а не пороги деградации качества модели.
EVIDENTLY_REPORTS_DIR = REPORTS_DIR / "evidently"
DRIFT_METHOD = "psi"
FEATURE_DRIFT_THRESHOLD = 0.1
DATASET_DRIFT_SHARE = 0.5
TARGET_DRIFT_THRESHOLD = 0.1

# Оценка справедливости по SEX: SEX используется только для группировки, в модель не передаётся.
FAIRNESS_REPORTS_DIR = REPORTS_DIR / "fairness"
# Исходная кодировка датасета; порядок сравнения — женщины относительно мужчин.
FAIRNESS_GROUPS = {"men": {"sex": 1, "label": "мужчины"}, "women": {"sex": 2, "label": "женщины"}}
FAIRNESS_BASE_GROUP = "men"
FAIRNESS_COMPARED_GROUP = "women"
# Условно благоприятный прогноз для Selection Rate, DPD и DI — отсутствие дефолта (0).
# Это не решение об одобрении кредита. Для TPR и FPR положительный класс — POSITIVE_CLASS.
FAVORABLE_PREDICTION = NEGATIVE_CLASS
# Правило четырёх пятых: эвристический ориентир, границы включаются в диапазон.
DI_RANGE = (0.8, 1.25)

# Исследование зависимости F1 от PSI (src.quality_experiment). Модель, порог классификации,
# Reference и random_state те же, что в сценариях дрейфа; прежние выборки не перезаписываются.
QUALITY_DATA_DIR = PROCESSED_DIR / "quality"
QUALITY_REPORTS_DIR = REPORTS_DIR / "quality"
QUALITY_S2_TARGET_RATES = (0.22, 0.30, 0.40, 0.50)
QUALITY_S3_INTENSITIES = tuple(range(0, 101, 10))  # интенсивность искажения, проценты

# Порог алерта по F1 класса 1. Единый источник для экспортёра метрик (ml_model_f1_threshold),
# отчётов эксперимента и правила ModelF1Degradation, которое сравнивает F1 с этой метрикой.
# Обоснование — README и reports/quality/f1_alert_threshold.json. Это не порог
# классификации CatBoost и не порог PSI Evidently.
F1_ALERT_THRESHOLD = 0.53

# Экспортёр метрик качества (src.metrics_exporter): активный сценарий задаётся локальным файлом.
ACTIVE_SCENARIO_FILE = PROJECT_ROOT / "monitoring" / "active_scenario.json"
EXPORTER_SCENARIOS = ("S0", "S1", "S2", "S3")
EXPORTER_PORT = 8000
