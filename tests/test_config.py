"""Configs: every file in configs/ is valid, overrides are typed, mistakes are refused."""
from pathlib import Path

from predation import train_cotrain, train_predator, train_victim
from predation.launch import KINDS, kind_of, parse_seeds
from predation.tests.helpers import run_tests
from predation.utils.config import apply_overrides, load_config, parse_value

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def refused(module, cfg: dict) -> bool:
    try:
        module.validate_config(cfg)
    except ValueError:
        return True
    return False


def test_every_config_file_is_valid():
    files = sorted(CONFIGS.rglob("*.yaml"))
    assert len(files) >= 28
    for path in files:
        cfg = load_config(path)
        kind = kind_of(cfg)
        assert kind == path.relative_to(CONFIGS).parts[0], path
        KINDS[kind]["module"].validate_config(cfg)


def test_override_values_are_typed():
    expected = {"512": 512, "3e-4": 3e-4, "null": None, "true": True, "abc": "abc", "0.5": 0.5}
    for text, value in expected.items():
        assert parse_value(text) == value and type(parse_value(text)) is type(value)


def test_overrides_do_not_touch_the_original():
    cfg = {"env": {"B": 1}}
    changed = apply_overrides(cfg, ["env.B=512", "ppo.lr=1e-3"])
    assert changed == {"env": {"B": 512}, "ppo": {"lr": 1e-3}} and cfg == {"env": {"B": 1}}


def test_mistakes_are_refused():
    victim = load_config(CONFIGS / "victim/victim_lagrangian_mdd.yaml")
    assert refused(train_victim, apply_overrides(victim, ["env.gama=1"]))
    assert refused(train_victim, apply_overrides(victim, ["agent=dqn"]))
    assert refused(train_victim, {**victim, "extra": {}})
    predator = load_config(sorted((CONFIGS / "predator/uniform_clearing").glob("*.yaml"))[0])
    assert refused(train_predator, {**predator, "victim": {}})
    assert refused(train_predator, {**predator, "victim": {"run": "x", "seed": 0, "seeds": [0]}})
    assert refused(train_predator, apply_overrides(predator, ["predator.action=jump"]))
    cotrain = load_config(CONFIGS / "cotrain/cotrain_lagrangian_mdd.yaml")
    assert refused(train_cotrain, {**cotrain, "cotrain": {}})
    assert refused(train_cotrain, apply_overrides(cotrain, ["cotrain.lolla=1"]))


def test_seed_lists():
    assert parse_seeds(["0-4"]) == [0, 1, 2, 3, 4] and parse_seeds(["7", "2-3", "3"]) == [2, 3, 7]


if __name__ == "__main__":
    run_tests(globals())
