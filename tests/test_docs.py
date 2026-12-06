"""Phase 12 tests: the headline numbers in the README and model card match the reports.

Documents are edited by hand, reports are written by code; this keeps the two from drifting
apart. Skipped where the reports are absent (e.g. inside the Docker test image).
"""

import json
from pathlib import Path

import pytest

FINAL = Path("reports/final_m5_sample5pct-seed42.json")
DOCS = {
    name: Path(name).read_text(encoding="utf-8") for name in ("README.md", "docs/model_card.md")
}


@pytest.fixture(scope="module")
def final():
    if not FINAL.is_file():
        pytest.skip(f"{FINAL} not present")
    return json.loads(FINAL.read_text(encoding="utf-8"))


@pytest.mark.parametrize("doc", list(DOCS))
def test_headline_wrmsse_matches_the_final_report(final, doc):
    for model in ("lightgbm_tuned", "timesfm_3p0"):
        value = f"{final['test'][model]['wrmsse']:.4f}"
        assert value in DOCS[doc], f"{doc} does not show {model} test WRMSSE {value}"


@pytest.mark.parametrize("doc", list(DOCS))
def test_coverage_matches_the_final_report(final, doc):
    entry = final["conformal"]["lightgbm_tuned / point"]
    for key in ("coverage_95", "coverage_99"):
        assert f"{entry[key]:.1%}" in DOCS[doc], f"{doc} does not show {key} {entry[key]:.1%}"


def test_primary_verdicts_match_the_final_report(final):
    primary = final["primary"]
    assert primary["WRMSSE"]["verdict"] == "lightgbm_tuned better"
    wspl = next(v for k, v in primary.items() if k.startswith("WSPL"))
    assert wspl["verdict"] == "timesfm_3p0 better"
    assert f"{wspl['a']:.4f}" in DOCS["README.md"] and f"{wspl['b']:.4f}" in DOCS["README.md"]


def test_every_report_named_in_the_readme_is_committed():
    import re

    named = set(re.findall(r"`(reports/[\w.\-]+\.md)`", DOCS["README.md"]))
    assert named, "the README names no reports"
    if not FINAL.is_file():
        pytest.skip("committed reports not present")
    missing = sorted(p for p in named if not Path(p).is_file())
    assert not missing, f"README names reports that do not exist: {missing}"
