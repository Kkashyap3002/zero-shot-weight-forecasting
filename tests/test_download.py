import io
import subprocess
import zipfile

import pytest
from pydantic import ValidationError

from forecast_lab.config import DataConfig, ElectricityConfig, M5Config, load_data_config
from forecast_lab.data import download
from forecast_lab.data.checksums import (
    build_manifest,
    sha256_file,
    verify_manifest,
    write_manifest,
)
from forecast_lab.data.download import (
    ensure_electricity,
    ensure_m5,
    register_or_verify,
    run_dataset,
)

# ---------------------------------------------------------------- config


def test_data_config_loads_from_repo_file():
    cfg = load_data_config("configs/data.yaml")
    assert cfg.task.horizon == 28
    assert cfg.task.season_length == 7
    assert cfg.m5.kaggle_competition == "m5-forecasting-accuracy"
    assert cfg.m5.required_files == (
        "calendar.csv",
        "sales_train_evaluation.csv",
        "sell_prices.csv",
    )


def test_data_config_rejects_unknown_key():
    with pytest.raises(ValidationError):
        DataConfig.model_validate({"m5": {"kagle_competition": "typo"}})


def test_horizon_must_be_positive():
    with pytest.raises(ValidationError):
        DataConfig.model_validate({"task": {"horizon": 0}})


# ---------------------------------------------------------------- checksums


def test_sha256_known_value(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_manifest_roundtrip_and_tamper_detection(tmp_path):
    (tmp_path / "a.csv").write_text("1,2,3\n")
    (tmp_path / "b.csv").write_text("4,5,6\n")
    manifest_path = tmp_path / "manifests" / "x.json"
    write_manifest(manifest_path, tmp_path, ["a.csv", "b.csv"])
    assert verify_manifest(manifest_path, tmp_path) == []

    (tmp_path / "a.csv").write_text("1,2,9\n")  # same size, different content
    assert verify_manifest(manifest_path, tmp_path) == ["a.csv: SHA-256 differs from manifest"]

    (tmp_path / "b.csv").write_text("4,5,6,7\n")  # different size
    problems = verify_manifest(manifest_path, tmp_path)
    assert any(p.startswith("b.csv: size") for p in problems)

    (tmp_path / "b.csv").unlink()
    assert "b.csv: missing" in verify_manifest(manifest_path, tmp_path)


def test_build_manifest_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_manifest(tmp_path, ["nope.csv"])


def test_register_then_verify_then_mismatch(tmp_path):
    (tmp_path / "f.csv").write_text("x")
    manifest = tmp_path / "m" / "d.json"
    assert register_or_verify(manifest, tmp_path, ("f.csv",)) == "written"
    assert register_or_verify(manifest, tmp_path, ("f.csv",)) == "verified"
    (tmp_path / "f.csv").write_text("y")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        register_or_verify(manifest, tmp_path, ("f.csv",))


# ---------------------------------------------------------------- M5 download


def _write_m5_files(folder, cfg):
    for name in cfg.required_files:
        (folder / name).write_text("stub")


def test_ensure_m5_skips_download_when_files_exist(tmp_path):
    cfg = M5Config()
    folder = tmp_path / cfg.raw_subdir
    folder.mkdir()
    _write_m5_files(folder, cfg)
    out = ensure_m5(cfg, tmp_path, run=lambda *a, **k: pytest.fail("kaggle must not be called"))
    assert out == tmp_path / cfg.raw_subdir


def test_ensure_m5_calls_kaggle_cli_with_documented_syntax(tmp_path, monkeypatch):
    cfg = M5Config()
    monkeypatch.setattr(download.shutil, "which", lambda _: "/fake/kaggle")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        _write_m5_files(tmp_path / cfg.raw_subdir, cfg)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    ensure_m5(cfg, tmp_path, run=fake_run)
    assert calls == [
        [
            "/fake/kaggle",
            "competitions",
            "download",
            "m5-forecasting-accuracy",  # positional, not -c
            "-p",
            str(tmp_path / "m5"),
            "--unzip",
        ]
    ]


def test_ensure_m5_gives_manual_steps_when_kaggle_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(download.shutil, "which", lambda _: None)
    with pytest.raises(FileNotFoundError, match="Join Competition"):
        ensure_m5(M5Config(), tmp_path, run=lambda *a, **k: pytest.fail("should not run"))


def test_ensure_m5_reports_failed_kaggle_call(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(download.shutil, "which", lambda _: "/fake/kaggle")

    def failing_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="403 - Forbidden")

    with pytest.raises(FileNotFoundError, match="sales_train_evaluation.csv"):
        ensure_m5(M5Config(), tmp_path, run=failing_run)
    assert "403 - Forbidden" in capsys.readouterr().out


# ---------------------------------------------------------------- electricity download


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_ensure_electricity_extracts_only_expected_member(tmp_path):
    cfg = ElectricityConfig()
    payload = _zip_bytes({"../evil.txt": b"bad", cfg.data_file: b"hello"})
    out = ensure_electricity(cfg, tmp_path / "raw", opener=lambda _url, **_kw: io.BytesIO(payload))
    assert (out / cfg.data_file).read_bytes() == b"hello"
    assert not (tmp_path / "evil.txt").exists()
    assert not (out / "evil.txt").exists()
    assert not (out / cfg.zip_name).exists()  # zip removed after extraction


def test_ensure_electricity_skips_when_present(tmp_path):
    cfg = ElectricityConfig()
    folder = tmp_path / cfg.raw_subdir
    folder.mkdir()
    (folder / cfg.data_file).write_text("already here")

    def no_network(_url, **_kw):
        raise AssertionError("must not download")

    assert ensure_electricity(cfg, tmp_path, opener=no_network) == folder


def test_ensure_electricity_missing_member(tmp_path):
    payload = _zip_bytes({"other.txt": b"x"})
    with pytest.raises(FileNotFoundError, match="LD2011_2014.txt"):
        ensure_electricity(
            ElectricityConfig(), tmp_path, opener=lambda _url, **_kw: io.BytesIO(payload)
        )


# ---------------------------------------------------------------- orchestration


def test_run_dataset_verify_only_requires_files(tmp_path):
    cfg = DataConfig()
    with pytest.raises(FileNotFoundError, match="not present"):
        run_dataset("m5", cfg, tmp_path / "raw", tmp_path / "man", verify_only=True)


def test_run_dataset_m5_writes_then_verifies_manifest(tmp_path, capsys):
    cfg = DataConfig()
    raw = tmp_path / "raw"
    (raw / cfg.m5.raw_subdir).mkdir(parents=True)
    _write_m5_files(raw / cfg.m5.raw_subdir, cfg.m5)
    manifests = tmp_path / "man"

    run_dataset("m5", cfg, raw, manifests, verify_only=False)
    assert (manifests / "m5.json").is_file()
    assert "commit this manifest" in capsys.readouterr().out

    run_dataset("m5", cfg, raw, manifests, verify_only=True)
    assert "manifest verified" in capsys.readouterr().out


def test_run_dataset_unknown_name(tmp_path):
    with pytest.raises(ValueError, match="unknown dataset"):
        run_dataset("nope", DataConfig(), tmp_path, tmp_path, verify_only=False)


class _Resp(io.BytesIO):
    def __init__(self, data: bytes, length: int):
        super().__init__(data)
        self.headers = {"Content-Length": str(length)}


def test_ensure_electricity_passes_timeout_and_detects_truncation(tmp_path):
    cfg = ElectricityConfig()
    payload = _zip_bytes({cfg.data_file: b"hello"})
    seen = {}

    def short_opener(url, **kw):
        seen.update(kw)
        return _Resp(payload[:10], length=len(payload))  # server cut the transfer

    with pytest.raises(OSError, match="ended early"):
        ensure_electricity(cfg, tmp_path, opener=short_opener)
    assert seen["timeout"] == download.DOWNLOAD_TIMEOUT_S
    assert not list((tmp_path / cfg.raw_subdir).glob("*.part"))  # no partial file left behind
