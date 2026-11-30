import pytest

from src.artifacts import sha256_file
from src.data import save_splits, split_dataset
from src.modeling import fit_model, save_model
from src.train import build_metadata
from tests.synthetic import FAST_PARAMS, DRIFT_THRESHOLD, make_processed, to_raw


@pytest.fixture
def processed():
    return make_processed()


@pytest.fixture
def raw(processed):
    return to_raw(processed)


@pytest.fixture
def drift_inputs(tmp_path):
    """Синтетическая модель с порогом DRIFT_THRESHOLD и current.csv в отдельном каталоге.

    Как и src.train, метаданные содержат SHA-256 Current в split.files.current.
    """
    splits = split_dataset(make_processed(n=1500, seed=21, repeated=10))
    model = fit_model(splits["train"], FAST_PARAMS)
    paths = save_splits({"current": splits["current"]}, tmp_path / "processed")
    preparation = {
        "dataset": {"sha256": "synthetic"},
        "split": {"method": "test",
                  "files": {"current": {"path": "processed/current.csv",
                                        "sha256": sha256_file(paths["current"])}}},
    }
    metadata = build_metadata(model, preparation, {"selected_threshold": DRIFT_THRESHOLD},
                              FAST_PARAMS, len(splits["train"]), 0.0)
    save_model(model, metadata, tmp_path / "models")
    return tmp_path
