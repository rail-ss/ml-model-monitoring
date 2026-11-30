import pytest

from tests.synthetic import make_processed, to_raw


@pytest.fixture
def processed():
    return make_processed()


@pytest.fixture
def raw(processed):
    return to_raw(processed)
