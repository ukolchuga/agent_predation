"""Add or refresh the TensorBoard HParams entry of finished runs."""
import json
import sys

import yaml

from predation.utils.hparams_log import (predator_hparams, predator_metrics, victim_hparams,
                                   victim_metrics, write_hparams)
from predation.train_victim import AGENTS
from predation.utils.run_io import RUNS_DIR


def main():
    names = sys.argv[1:] or sorted(p.name for p in RUNS_DIR.iterdir() if p.is_dir())
    done = skipped = 0
    for name in names:
        for run_dir in sorted((RUNS_DIR / name).glob("seed*")):
            if not (run_dir / "config.yaml").exists() or not (run_dir / "summary.json").exists():
                skipped += 1
                continue
            cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
            summary = json.loads((run_dir / "summary.json").read_text())
            if "victim" in cfg:
                vseed = summary["victim_seed"]
                victim_dir = RUNS_DIR / cfg["victim"]["run"] / f"seed{vseed[0] if isinstance(vseed, list) else vseed}"
                victim_cfg = yaml.safe_load((victim_dir / "config.yaml").read_text())
                values = predator_hparams(cfg, victim_cfg, summary["info_level"],
                                          summary.get("drift_neutral", True), summary.get("warmup", 0))
                metrics = predator_metrics(summary)
            else:
                values = victim_hparams(cfg, AGENTS[cfg.get("agent", "ppo")][1])
                metrics = victim_metrics(summary)
            write_hparams(run_dir, values, metrics)
            done += 1
    print(f"HParams written for {done} runs, {skipped} unfinished skipped")


if __name__ == "__main__":
    main()
