import pytest

from disaster_ai.scenario import run_scenario
from disaster_ai.training import evaluate_all, train_all


@pytest.fixture(scope="session")
def models(tmp_path_factory):
    return train_all(tmp_path_factory.mktemp("models"), seed=7, quick=True)


@pytest.fixture(scope="session")
def report(models):
    return evaluate_all(models)


@pytest.fixture(scope="session")
def drill(models, tmp_path_factory):
    """(run directory, state) of one complete drill."""
    out = tmp_path_factory.mktemp("run")
    return out, run_scenario(models, out, seed=7)
