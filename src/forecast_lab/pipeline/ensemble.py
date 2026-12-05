"""Phase 10a: one pre-declared ensemble, checked on validation only (``make ensemble``).

Tuned LightGBM is the most accurate model at the aggregated levels and TimesFM 3.0 at item x
store (D-057), so their equal-weight average is the one combination worth testing. It is fixed
before it is scored (members, equal weights, the rule below) and built from the saved
validation forecasts, so it costs seconds and never touches the test window.

**Rule (D-060):** the ensemble joins the frozen test plan only if its mean validation WRMSSE is
lower than the reference's *and* it is lower in at least 2 of the 3 windows. The report states
the outcome; no judgement is involved.

The ensemble's forecasts are saved like any model's, so ``make scoreboard`` and
``make conformal`` include it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from forecast_lab.config import (
    EnsembleConfig,
    config_hash,
    deep_merge,
    load_backtest_config,
    load_data_config,
    load_models_config,
    load_project_config,
    load_yaml,
)
from forecast_lab.data.prepared import dataset_version, load_sales, prepared_dir
from forecast_lab.evaluation.metrics import KEYS
from forecast_lab.pipeline.backtest import _md_table, sales_columns, validation_windows
from forecast_lab.pipeline.horizon import load_forecasts
from forecast_lab.pipeline.scoreboard import level_table, score_all, summary

MIN_WINDOW_WINS = 2


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Equal-weight mean of the members' point forecasts for one window.

    Raises:
        ValueError: If the members do not forecast exactly the same (series, day) rows.
    """
    base = frames[0][KEYS].astype({"unique_id": str})
    total = frames[0]["y_hat"].to_numpy(dtype="float64").copy()
    order = pd.MultiIndex.from_frame(base)
    for frame in frames[1:]:
        other = frame.astype({"unique_id": str}).set_index(KEYS)["y_hat"]
        if len(other) != len(base) or other.index.has_duplicates:
            raise ValueError("ensemble members forecast different rows")
        aligned = other.reindex(order)
        if aligned.isna().any():
            raise ValueError("ensemble members forecast different rows")
        total += aligned.to_numpy(dtype="float64")
    return base.assign(y_hat=total / len(frames))


def build(
    forecasts: dict[str, dict[str, pd.DataFrame]], cfg: EnsembleConfig
) -> dict[str, pd.DataFrame]:
    """The ensemble's forecast per window, from the members' saved forecasts."""
    windows = forecasts[cfg.members[0]].keys()
    return {w: combine([forecasts[m][w] for m in cfg.members]) for w in windows}


def passes(scores: pd.DataFrame, name: str, reference: str) -> tuple[bool, str]:
    """Apply the pre-declared rule to scoreboard rows (``model, window, wrmsse``).

    Returns:
        ``(passed, one-line reason)``.
    """
    table = scores.pivot_table(index="window", columns="model", values="wrmsse")
    wins = int((table[name] < table[reference]).sum())
    ens, ref = float(table[name].mean()), float(table[reference].mean())
    passed = ens < ref and wins >= MIN_WINDOW_WINS
    verdict = "passes" if passed else "fails"
    reason = (
        f"{name} {verdict}: mean WRMSSE {ens:.4f} vs {reference} {ref:.4f}, "
        f"lower in {wins} of {len(table)} windows (needs lower mean and >= {MIN_WINDOW_WINS})"
    )
    return passed, reason


def save(ensemble: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Write ``<out_dir>/<window>.parquet``, the layout every later stage reads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for window, frame in ensemble.items():
        frame.to_parquet(out_dir / f"{window}.parquet", index=False)


def write_report(
    scores: pd.DataFrame,
    reason: str,
    cfg: EnsembleConfig,
    dataset: str,
    tag: str,
    provenance: dict[str, str],
    reports_dir: Path,
) -> Path:
    """Write ``reports/ensemble_<dataset>_<tag>.md|csv``: the rule's outcome and the scores."""
    lines = [
        f"# Pre-declared ensemble on validation: {dataset} ({tag})",
        "",
        f"`{cfg.name}` = equal-weight mean of {', '.join(f'`{m}`' for m in cfg.members)}, "
        "built from the saved validation forecasts and scored with the scoreboard's scorer. "
        f"Rule (D-060): lower mean WRMSSE than `{cfg.reference}` and lower in at least "
        f"{MIN_WINDOW_WINS} of the windows.",
        "",
        *(f"- {k}: `{v}`" for k, v in provenance.items()),
        "",
        f"**Outcome:** {reason}",
        "",
        "## Scores",
        "",
        *_md_table(summary(scores), "model"),
        "",
        "## RMSSE by aggregation level",
        "",
        *_md_table(level_table(scores), "model"),
        "",
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = reports_dir / f"ensemble_{dataset}_{tag}"
    scores.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return stem.with_suffix(".md")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (``make ensemble``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=["m5", "electricity", "all"], default="m5")
    parser.add_argument("--subset", choices=["sample", "stores", "full"], default=None)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--forecasts-dir", default="data/interim/forecasts")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--no-track", action="store_true", help="skip MLflow logging")
    args = parser.parse_args(argv)

    cfg = load_backtest_config(args.backtest_config)
    ens_cfg = load_models_config(args.models_config).ensemble
    data_cfg = load_data_config(args.data_config)
    if args.subset:
        data_cfg = data_cfg.model_copy(
            update={"subset": data_cfg.subset.model_copy(update={"mode": args.subset})}
        )
    raw_cfg = deep_merge(
        deep_merge(load_yaml(args.base_config), load_yaml(args.backtest_config)),
        {"models": {"ensemble": ens_cfg.model_dump(mode="json")}},
    )

    for dataset in ("m5", "electricity"):
        if args.dataset not in (dataset, "all"):
            continue
        folder = prepared_dir(args.processed_dir, dataset, data_cfg)
        tag = folder.name
        sales = load_sales(folder, columns=sales_columns(dataset))
        windows = validation_windows(sales, cfg)
        root = Path(args.forecasts_dir) / dataset / tag
        forecasts = load_forecasts(root, ens_cfg.members, windows)
        missing = sorted(set(ens_cfg.members) - set(forecasts))
        if missing:
            print(f"[{dataset}] no saved forecasts for {missing}; skipped")
            continue
        ensemble = build(forecasts, ens_cfg)
        save(ensemble, root / ens_cfg.name)
        scores = score_all(sales, forecasts | {ens_cfg.name: ensemble}, cfg, dataset)
        _, reason = passes(scores, ens_cfg.name, ens_cfg.reference)
        version = dataset_version(folder)
        provenance = {"dataset_version": version, "config_hash": config_hash(raw_cfg)}
        report = write_report(
            scores, reason, ens_cfg, dataset, tag, provenance, Path(args.reports_dir)
        )
        print(f"[{dataset}] wrote {report}")
        print(summary(scores).round(4).to_string())
        print(reason)
        if not args.no_track:
            _log(scores, reason, raw_cfg, Path(args.base_config), version, dataset, tag, report)


def _log(
    scores: pd.DataFrame,
    reason: str,
    raw_cfg: dict,
    base: Path,
    version: str,
    dataset: str,
    tag: str,
    report: Path,
) -> None:
    import mlflow

    from forecast_lab.tracking import tracked_run

    project = load_project_config(base)
    tags = {"stage": "analysis", "phase": "10a", "dataset": dataset, "subset": tag}
    with tracked_run(f"ensemble-{dataset}", project.tracking, raw_cfg, version, tags):
        for model, row in summary(scores).iterrows():
            mlflow.log_metrics({f"{model}_{k}": float(v) for k, v in row.items()})
        mlflow.set_tag("ensemble_rule", reason)
        mlflow.log_artifact(str(report))
        mlflow.log_artifact(str(report.with_suffix(".csv")))


if __name__ == "__main__":
    main()
