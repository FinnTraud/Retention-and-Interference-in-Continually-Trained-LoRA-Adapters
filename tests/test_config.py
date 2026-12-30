from pathlib import Path

import pytest

from lora_retention.config import config_from_dict, load_config

EXPERIMENTS = sorted(Path(__file__).resolve().parents[1].joinpath("experiments").glob("*.yaml"))


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_every_experiment_file_loads(path):
    cfg = load_config(path)
    assert cfg.name == path.stem


def test_unknown_key_fails():
    with pytest.raises(ValueError, match="Unknown keys"):
        config_from_dict({"name": "x", "condition": "rag", "lora": {"rnak": 8}})


def test_stages_must_increase():
    with pytest.raises(ValueError, match="strictly increasing"):
        config_from_dict({"name": "x", "condition": "rag", "data": {"stages": [100, 50]}})


def test_unknown_condition_fails():
    with pytest.raises(ValueError, match="condition"):
        config_from_dict({"name": "x", "condition": "magic"})
