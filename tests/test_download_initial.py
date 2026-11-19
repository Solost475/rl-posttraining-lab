import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import download_initial

REVISION = "a" * 40


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    api = Mock()
    api.model_info.return_value.sha = REVISION

    def create_snapshot(*, local_dir: Path, **kwargs: object) -> str:
        assert local_dir.is_dir()
        assert not any(local_dir.iterdir())
        for filename in download_initial.REQUIRED_FILES:
            (local_dir / filename).write_bytes(b"test fixture")
        return str(local_dir)

    download = Mock(side_effect=create_snapshot)
    monkeypatch.setattr(download_initial, "HfApi", Mock(return_value=api))
    monkeypatch.setattr(download_initial, "snapshot_download", download)
    return api, download


def test_download_records_exact_revision_and_local_path(
    tmp_path: Path, hub: tuple[Mock, Mock]
) -> None:
    api, download = hub
    cache_root = tmp_path / "cache"
    manifest_path = tmp_path / "data" / "initial_model.json"

    manifest = download_initial.download_initial(cache_root, manifest_path)

    api.model_info.assert_called_once_with(download_initial.MODEL_ID, revision=None)
    model_dir = Path(manifest["local_path"])
    assert model_dir.parent == cache_root
    download.assert_called_once_with(
        repo_id=download_initial.MODEL_ID,
        revision=REVISION,
        local_dir=model_dir,
        allow_patterns=download_initial.DOWNLOAD_PATTERNS,
    )
    assert manifest == {
        "model_id": download_initial.MODEL_ID,
        "revision": REVISION,
        "local_path": str(model_dir),
    }
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest


def test_requested_revision_is_resolved_before_download(
    tmp_path: Path, hub: tuple[Mock, Mock]
) -> None:
    api, download = hub

    download_initial.download_initial(
        tmp_path / "cache", tmp_path / "initial.json", revision="chosen-ref"
    )

    api.model_info.assert_called_once_with(
        download_initial.MODEL_ID, revision="chosen-ref"
    )
    assert download.call_args.kwargs["revision"] == REVISION


def test_existing_manifest_is_not_overwritten(
    tmp_path: Path, hub: tuple[Mock, Mock]
) -> None:
    api, download = hub
    manifest_path = tmp_path / "initial.json"
    original = '{"revision": "original"}\n'
    manifest_path.write_text(original, encoding="utf-8")

    with pytest.raises(FileExistsError, match="reuse the recorded checkpoint"):
        download_initial.download_initial(tmp_path / "cache", manifest_path)

    assert manifest_path.read_text(encoding="utf-8") == original
    assert not (tmp_path / "cache").exists()
    api.model_info.assert_not_called()
    download.assert_not_called()


def test_missing_commit_does_not_start_download(
    tmp_path: Path, hub: tuple[Mock, Mock]
) -> None:
    api, download = hub
    api.model_info.return_value.sha = None
    manifest_path = tmp_path / "initial.json"

    with pytest.raises(RuntimeError, match="commit revision"):
        download_initial.download_initial(tmp_path / "cache", manifest_path)

    assert not manifest_path.exists()
    assert not (tmp_path / "cache").exists()
    download.assert_not_called()


def test_download_failure_does_not_write_manifest(
    tmp_path: Path, hub: tuple[Mock, Mock]
) -> None:
    _, download = hub
    download.side_effect = RuntimeError("download failed")
    manifest_path = tmp_path / "initial.json"

    with pytest.raises(RuntimeError, match="download failed"):
        download_initial.download_initial(tmp_path / "cache", manifest_path)

    assert not manifest_path.exists()


@pytest.mark.parametrize("missing_file", download_initial.REQUIRED_FILES)
def test_missing_checkpoint_file_does_not_write_manifest(
    missing_file: str, tmp_path: Path, hub: tuple[Mock, Mock]
) -> None:
    _, download = hub

    def incomplete_snapshot(*, local_dir: Path, **kwargs: object) -> str:
        for filename in download_initial.REQUIRED_FILES:
            if filename != missing_file:
                (local_dir / filename).write_bytes(b"test fixture")
        return str(local_dir)

    download.side_effect = incomplete_snapshot
    manifest_path = tmp_path / "initial.json"

    with pytest.raises(FileNotFoundError, match="missing"):
        download_initial.download_initial(tmp_path / "cache", manifest_path)

    assert not manifest_path.exists()


def test_download_uses_separate_empty_directories(
    tmp_path: Path, hub: tuple[Mock, Mock]
) -> None:
    cache_root = tmp_path / "cache"

    first = download_initial.download_initial(cache_root, tmp_path / "first.json")
    second = download_initial.download_initial(cache_root, tmp_path / "second.json")

    assert first["local_path"] != second["local_path"]
    assert Path(first["local_path"]).is_dir()
    assert Path(second["local_path"]).is_dir()


def test_cli_reports_checkpoint_and_manifest(
    tmp_path: Path,
    hub: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_path = tmp_path / "initial.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_initial.py",
            "--cache-root",
            str(tmp_path / "cache"),
            "--manifest",
            str(manifest_path),
            "--revision",
            "chosen-ref",
        ],
    )

    download_initial.main()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = capsys.readouterr().out
    assert f"Revision: {REVISION}" in output
    assert f"Model directory: {manifest['local_path']}" in output
    assert f"Manifest: {manifest_path}" in output
    hub[0].model_info.assert_called_once_with(
        download_initial.MODEL_ID, revision="chosen-ref"
    )
