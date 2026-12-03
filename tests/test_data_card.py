import json

import numpy as np
import pytest

from forecast_lab.config import ElectricityConfig, M5Config
from forecast_lab.data.card import (
    electricity_card,
    leading_zero_stats,
    m5_card,
    render_markdown,
    write_card,
)


def test_leading_zero_stats_hand_computed():
    values = np.array(
        [
            [0, 0, 3, 0, 2, 1, 0, 4, 0, 2],  # 2 leading zeros, 3 zeros afterwards of 8 days
            [1] * 10,  # no zeros at all
            [0] * 10,  # never sold
            [0, 0, 0, 0, 0, 0, 5, 0, 0, 1],  # 6 leading zeros, 2 zeros afterwards of 4 days
        ]
    )
    s = leading_zero_stats(values)
    assert s["series_never_sold"] == 1
    assert s["series_with_leading_zeros"] == 3
    assert s["leading_zero_cells_share"] == pytest.approx(18 / 40)
    assert s["zero_share_all_cells"] == pytest.approx(23 / 40)
    # zeros after first sale: 3 + 0 + 0 + 2 = 5, over live days 8 + 10 + 0 + 4 = 22
    assert s["zero_share_after_first_sale"] == pytest.approx(5 / 22)
    # per-series fractions: 3/8, 0, (undefined), 2/4 -> median 0.375
    assert s["median_series_zero_share_after_first_sale"] == pytest.approx(0.375)
    assert s["series_over_half_zeros_after_first_sale"] == 0


def test_m5_card_hand_computed(mini_m5):
    card = m5_card(mini_m5, M5Config())
    sales = card["sales"]
    assert sales["bottom_level_series"] == 4
    assert sales["day_columns"] == 10
    assert sales["series_day_cells"] == 40
    assert (sales["first_date"], sales["last_date"]) == ("2011-01-29", "2011-02-07")
    assert sales["max_daily_units"] == 5
    assert sales["negative_values"] == 0
    assert sales["series_never_sold"] == 1

    levels = card["hierarchy_series_per_level"]
    assert levels == {
        1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 4, 7: 4, 8: 4, 9: 4, 10: 2, 11: 4, 12: 4,
    }  # fmt: skip
    assert card["hierarchy_total_series"] == 35
    assert card["states"] == ["CA", "TX"]

    cal = card["calendar"]
    assert cal["rows"] == 12
    assert cal["last_date"] == "2011-02-09"  # calendar extends past the sales window
    assert cal["days_with_event"] == 1
    assert cal["snap_day_share"]["snap_CA"] == pytest.approx(0.25)
    assert cal["snap_day_share"]["snap_WI"] == 0.0

    prices = card["prices"]
    assert prices["rows"] == 6
    assert (prices["items"], prices["stores"]) == (2, 2)
    assert prices["null_prices"] == 0
    assert (prices["min_price"], prices["max_price"]) == (1.5, 9.0)


def test_m5_card_rejects_days_missing_from_calendar(mini_m5):
    cal_path = mini_m5 / "calendar.csv"
    lines = cal_path.read_text().splitlines()
    cal_path.write_text("\n".join(lines[:6]) + "\n")  # keep only d_1..d_5
    with pytest.raises(ValueError, match="missing from calendar"):
        m5_card(mini_m5, M5Config())


def test_electricity_card(tmp_path):
    cfg = ElectricityConfig()
    (tmp_path / cfg.data_file).write_text(
        '"";"MT_001";"MT_002"\n'
        '"2011-01-01 00:15:00";0;1,5\n'
        '"2011-01-01 00:30:00";0;0\n'
        '"2011-01-01 00:45:00";2;0\n'
        '"2011-01-01 01:00:00";3;1\n'
    )
    card = electricity_card(tmp_path, cfg)
    assert (card["rows"], card["series"]) == (4, 2)
    assert card["most_common_step"] == "0 days 00:15:00"
    assert card["nan_cells"] == 0
    assert card["series_with_leading_zeros"] == 1  # MT_001 starts with two zero rows


def test_write_card_and_markdown(mini_m5, tmp_path):
    card = m5_card(mini_m5, M5Config())
    manifest = tmp_path / "m5.json"
    manifest.write_text(json.dumps({"files": {"calendar.csv": {"bytes": 10, "sha256": "ab" * 32}}}))
    md_path = write_card(card, tmp_path / "reports", manifest)
    text = md_path.read_text()
    assert "# Data card: m5" in text
    assert "calendar.csv" in text
    assert "bottom_level_series" in text
    saved = json.loads((tmp_path / "reports" / "data_card_m5.json").read_text())
    assert saved["sales"]["bottom_level_series"] == 4


def test_render_markdown_without_manifest(mini_m5):
    text = render_markdown(m5_card(mini_m5, M5Config()), manifest=None)
    assert "Files (from manifest)" not in text


def test_cli_entry_points_end_to_end(mini_m5, tmp_path, capsys):
    """`download --verify-only` then `card`, exactly as `make data-verify data-card` run them."""
    from forecast_lab.data import card as card_cli
    from forecast_lab.data import download as download_cli

    raw, manifests, reports = mini_m5.parent, tmp_path / "man", tmp_path / "reports"
    common = ["--config", "configs/data.yaml", "--raw-dir", str(raw)]

    download_cli.main([*common, "--dataset", "m5", "--manifest-dir", str(manifests)])
    download_cli.main(
        [*common, "--dataset", "m5", "--manifest-dir", str(manifests), "--verify-only"]
    )
    card_cli.main(
        [
            *common,
            "--dataset",
            "m5",
            "--manifest-dir",
            str(manifests),
            "--reports-dir",
            str(reports),
        ]
    )

    assert "manifest verified" in capsys.readouterr().out
    md = (reports / "data_card_m5.md").read_text()
    assert "sales_train_evaluation.csv" in md  # file table came from the manifest
    assert (reports / "data_card_m5.json").is_file()
