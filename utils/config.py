"""YAML configs: loading, --set overrides, validation, command line of the training scripts."""
import argparse
import copy

import yaml

TRAIN_KEYS = {"iterations", "log_every", "eval_episodes"}
SHORTCUTS = {"iterations": "train.iterations", "B": "env.B", "T": "env.T", "name": "name"}


def load_config(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_value(text: str):
    """'512' -> 512, '3e-4' -> 0.0003, 'null' -> None, 'true' -> True, 'abc' -> 'abc'."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    return value


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """['env.B=512', ...] -> copy of cfg with the dotted keys set."""
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        *path, last = key.split(".")
        node = cfg
        for part in path:
            node = node.setdefault(part, {})
        node[last] = parse_value(text)
    return cfg


def add_override_args(parser: argparse.ArgumentParser):
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                        help="override config fields, e.g. env.mu=5e-4 ppo.lr=1e-3")
    group = parser.add_argument_group("shortcuts for --set")
    group.add_argument("--iterations", type=int, help="= --set train.iterations=N")
    group.add_argument("--B", type=int, help="= --set env.B=N (parallel episodes per iteration)")
    group.add_argument("--T", type=int, help="= --set env.T=N (steps per episode)")
    group.add_argument("--name", help="= --set name=NAME (folder runs/NAME/)")


def collect_overrides(args) -> list[str]:
    overrides = list(args.set)
    set_keys = {item.partition("=")[0] for item in overrides}
    for flag, key in SHORTCUTS.items():
        value = getattr(args, flag)
        if value is None:
            continue
        if key in set_keys:
            raise ValueError(f"--{flag} and --set {key}=... both given")
        overrides.append(f"{key}={value}")
    return overrides


def check_sections(cfg: dict, allowed: dict, top: set = frozenset({"name"})):
    """allowed: {section: allowed keys}; top: plain keys outside sections."""
    unknown = set(cfg) - set(allowed) - set(top)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    for section, keys in allowed.items():
        bad = set(cfg.get(section, {}) or {}) - keys
        if bad:
            raise ValueError(f"unknown keys in '{section}': {sorted(bad)}; allowed: {sorted(keys)}")


def parse_cli(description: str, example: str) -> tuple:
    """Command line of a training script -> (args, config with overrides applied)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", help=f"path to a YAML config, e.g. {example}")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    add_override_args(parser)
    args = parser.parse_args()
    return args, apply_overrides(load_config(args.config), collect_overrides(args))
