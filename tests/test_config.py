from pathlib import Path

import pytest
from pydantic import ValidationError

from forecast_lab.config import (
    ProjectConfig,
    config_hash,
    deep_merge,
    load_project_config,
    load_yaml,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_base_config_loads_and_validates():
    cfg = load_project_config(REPO_ROOT / "configs" / "base.yaml")
    assert cfg.seed == 42
    assert cfg.tracking.tracking_uri.startswith("sqlite:///")


@pytest.mark.parametrize("name", ["data", "backtest", "features", "models", "conformal"])
def test_stage_configs_parse(name):
    assert isinstance(load_yaml(REPO_ROOT / "configs" / f"{name}.yaml"), dict)


def test_hash_ignores_key_order():
    a = {"seed": 1, "model": {"lr": 0.1, "depth": 6}}
    b = {"model": {"depth": 6, "lr": 0.1}, "seed": 1}
    assert config_hash(a) == config_hash(b)


def test_hash_changes_when_any_value_changes():
    a = {"seed": 1, "model": {"lr": 0.1}}
    b = {"seed": 1, "model": {"lr": 0.2}}
    assert config_hash(a) != config_hash(b)


def test_hash_same_for_dict_and_model():
    cfg = ProjectConfig(name="x", seed=0)
    assert config_hash(cfg) == config_hash(cfg.model_dump(mode="json"))


def test_unknown_key_is_rejected():
    # A typo like "sed" must fail, not silently fall back to a default.
    with pytest.raises(ValidationError):
        ProjectConfig.model_validate({"name": "x", "seed": 0, "sed": 1})


def test_negative_seed_rejected():
    with pytest.raises(ValidationError):
        ProjectConfig(name="x", seed=-1)


def test_deep_merge_overrides_nested_without_mutation():
    base = {"tracking": {"uri": "a", "exp": "e"}, "seed": 1}
    override = {"tracking": {"uri": "b"}}
    merged = deep_merge(base, override)
    assert merged == {"tracking": {"uri": "b", "exp": "e"}, "seed": 1}
    assert base["tracking"]["uri"] == "a"


def test_load_yaml_rejects_non_mapping(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("- just\n- a list\n")
    with pytest.raises(TypeError):
        load_yaml(p)
