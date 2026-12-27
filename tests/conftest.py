from pathlib import Path

import pytest

from tincast import TIN, load_tin

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def example_tin() -> TIN:
    return load_tin(str(EXAMPLES / "example_tin.json"))


@pytest.fixture
def dynamic_tin() -> TIN:
    return load_tin(str(EXAMPLES / "example_dynamic.json"))


@pytest.fixture
def examples_dir() -> Path:
    return EXAMPLES
