"""Smoke test for the tracking setup: ``make mlflow-check``.

Logs one run with a dummy metric so you can open the MLflow UI and confirm the
backend, experiment and provenance tags all work before any real model exists.
"""

from __future__ import annotations

import argparse

from forecast_lab.config import load_project_config, load_yaml
from forecast_lab.reproducibility import make_rng, set_global_seed
from forecast_lab.tracking import tracked_run


def main(argv: list[str] | None = None) -> None:
    """Log a single smoke run to MLflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args(argv)

    raw = load_yaml(args.config)
    cfg = load_project_config(args.config)
    set_global_seed(cfg.seed)
    rng = make_rng(cfg.seed)

    import mlflow

    with tracked_run("smoke-test", cfg.tracking, raw, dataset_version="none") as run:
        mlflow.log_param("seed", cfg.seed)
        mlflow.log_metric("dummy_metric", float(rng.normal()))
        print(f"Logged run {run.info.run_id} to {cfg.tracking.tracking_uri}")
        print("Inspect it with: make mlflow-ui")


if __name__ == "__main__":
    main()
