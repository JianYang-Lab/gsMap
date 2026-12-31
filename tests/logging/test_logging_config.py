import json
import logging
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from gsMap.utils.logging_config import (
    _reset_logging_for_tests,
    is_interactive_output,
    logged_stage,
    rebuild_log_index,
    stage_logging,
)


def test_beta_imports_share_the_same_session_and_sampler():
    from gsMap import logging_config, resource_usage
    from gsMap.config import track_resource_usage
    from gsMap.utils.resource_usage import ResourceMonitor

    assert logging_config.stage_logging is stage_logging
    assert resource_usage.ResourceMonitor is ResourceMonitor
    assert resource_usage.track_resource_usage is track_resource_usage


def test_manifest_write_failure_releases_logging_state(tmp_path, monkeypatch):
    from gsMap.utils import logging_config as logs

    logger = logging.getLogger("gsMap")
    state = logger.level, logger.propagate, logger.handlers[:], warnings.showwarning
    write = logs._atomic_json

    def fail_on_final_write(path, payload):
        if payload.get("status") == "complete" and "stages" in payload:
            raise OSError("disk full")
        write(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(logs, "_atomic_json", fail_on_final_write)
        with pytest.raises(OSError, match="disk full"), stage_logging(tmp_path, "report"):
            pass
    assert state == (logger.level, logger.propagate, logger.handlers, warnings.showwarning)
    with stage_logging(tmp_path, "report") as next_run:
        assert next_run.project_dir == tmp_path
    assert _manifest(next_run.run_dir)["status"] == "complete"


def test_batch_banner_and_duplicate_config(tmp_path, capsys, monkeypatch):
    from gsMap.config.decorators import show_banner

    with stage_logging(tmp_path, "quick_mode") as session:
        show_banner("quick_mode", "beta")
        config = SimpleNamespace(
            workdir=tmp_path, password="private", extra={"api-key": "private"}
        )
        session.record_config(config)
        with monkeypatch.context() as patch:
            writes = []
            patch.setattr(session, "_write_manifest", lambda: writes.append(True))
            session.record_config(config)
            assert not writes
            config.workdir = tmp_path / "new"
            session.record_config(config)
            assert len(writes) == 1
    out = capsys.readouterr().out
    assert "gsMap beta | quick-mode" in out
    assert "Started at:" not in out
    assert "private" not in session.manifest_path.read_text()


def test_rebuild_skips_corrupt_runs_and_missing_files(tmp_path):
    assert rebuild_log_index(tmp_path) == {}
    run = tmp_path / "logs/run"
    run.mkdir(parents=True)
    (run / "run_manifest.json").write_text("{")
    assert rebuild_log_index(tmp_path) == {}
    stages = [{"stage": "report", "log_file": "relative.log"}, {"log_file": "gone.log"}]
    (run / "run_manifest.json").write_text(json.dumps({"stages": stages}))
    (run / "relative.log").touch()
    index = rebuild_log_index(tmp_path)
    assert list(index) == ["report"]
    assert Path(index["report"]).resolve() == run / "relative.log"


def test_unsupported_symlinks_keep_log_and_manifest(tmp_path, monkeypatch, capsys):
    def unsupported(*args, **kwargs):
        raise OSError("links unavailable")

    monkeypatch.setattr(Path, "symlink_to", unsupported)
    with stage_logging(tmp_path, "report") as session:
        logging.getLogger("gsMap").info("kept")
    assert _manifest(session.run_dir)["status"] == "complete"
    assert "kept" in (session.run_dir / "05_report.log").read_text()
    assert "links unavailable" in capsys.readouterr().err


def test_rich_console_keeps_tracebacks_in_files(tmp_path, monkeypatch):
    import io

    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stderr", stream)
    with pytest.raises(RuntimeError, match="test error"), stage_logging(tmp_path, "report"):
        raise RuntimeError("test error")
    assert "test error" in stream.getvalue()
    assert "Traceback" not in stream.getvalue()
    assert "Traceback" in (tmp_path / "logs/latest/05_report.log").read_text()


def test_external_logger_with_similar_name_is_not_filtered(tmp_path):
    with stage_logging(tmp_path, "report") as session:
        logging.getLogger("gsMapPlugin").warning("plugin warning")
    assert "plugin warning" in (session.run_dir / "05_report.log").read_text()


@pytest.fixture(autouse=True)
def reset_gsmap_logging():
    _reset_logging_for_tests()
    yield
    _reset_logging_for_tests()


def _run_directories(project_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in (project_dir / "logs").iterdir()
        if path.name != "latest" and path.is_dir() and (path / "run_manifest.json").is_file()
    )


def _manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "run_manifest.json").read_text())


def test_console_levels_and_plain_debug_file(tmp_path, capsys):
    logger = logging.getLogger("gsMap.tests.logging")
    external_logger = logging.getLogger("test_external_dependency")

    with stage_logging(tmp_path, "latent_to_gene") as session:
        run_dir = session.run_dir
        console_modes = {
            getattr(handler, "_gsmap_console_mode", None)
            for handler in logging.getLogger("gsMap").handlers
            if getattr(handler, "_gsmap_managed_console", False)
        }
        assert console_modes == {"plain"}
        logger.debug("debug-only-message")
        logger.info("console-info-message")
        logger.warning("console-warning-message")
        external_logger.warning("external-warning-message")
        warnings.warn("captured-python-warning", UserWarning, stacklevel=1)

    captured = capsys.readouterr()
    assert "console-info-message" in captured.out
    assert "console-warning-message" not in captured.out
    assert "console-warning-message" in captured.err
    assert "debug-only-message" not in captured.out + captured.err
    assert "\x1b[" not in captured.out + captured.err
    assert len([line for line in captured.out.splitlines() if "console-info-message" in line]) == 1
    assert (
        len([line for line in captured.err.splitlines() if "console-warning-message" in line]) == 1
    )

    log_text = (run_dir / "02_latent_to_gene.log").read_text()
    assert "debug-only-message" in log_text
    assert "console-info-message" in log_text
    assert "console-warning-message" in log_text
    assert "external-warning-message" in log_text
    assert "captured-python-warning" in log_text
    assert "Stage resource summary" in log_text
    assert "Stage latent_to_gene completed in" in log_text
    assert "Stage latent_to_gene started | run_id=" in log_text
    for line in log_text.splitlines():
        prefix = line.split(" | ", maxsplit=1)[0]
        assert " run=" not in prefix
        assert " stage=" not in prefix
        assert " trait=" not in prefix
    assert "\x1b[" not in log_text

    manifest = _manifest(run_dir)
    assert manifest["status"] == "complete"
    assert manifest["stages"][0]["status"] == "complete"
    assert manifest["stages"][0]["log_file"] == str(run_dir / "02_latent_to_gene.log")
    assert "__latent_to_gene__" in run_dir.name
    latest_log = tmp_path / "logs" / "latest" / "02_latent_to_gene.log"
    assert latest_log.resolve() == run_dir / "02_latent_to_gene.log"
    assert latest_log.with_suffix(".manifest.json").resolve() == run_dir / "run_manifest.json"


def test_interactive_output_requires_a_real_tty():
    class FakeStream:
        def __init__(self, interactive: bool):
            self.interactive = interactive

        def isatty(self) -> bool:
            return self.interactive

    assert is_interactive_output(FakeStream(True))
    assert not is_interactive_output(FakeStream(False))
    assert not is_interactive_output(object())


def test_nested_stages_are_split_and_same_stage_is_idempotent(tmp_path):
    logger = logging.getLogger("gsMap.tests.logging")

    with stage_logging(tmp_path, "quick_mode") as session:
        run_dir = session.run_dir
        with stage_logging(tmp_path, "find_latent"):
            with stage_logging(tmp_path, "find_latent"):
                logger.info("nested-stage-message")

    quick_log = (run_dir / "quick_mode.log").read_text()
    stage_log = (run_dir / "01_find_latent.log").read_text()
    assert quick_log.count("nested-stage-message") == 1
    assert stage_log.count("nested-stage-message") == 1

    manifest = _manifest(run_dir)
    assert [(item["stage"], item["status"]) for item in manifest["stages"]] == [
        ("quick_mode", "complete"),
        ("find_latent", "complete"),
    ]


def test_caught_nested_same_stage_failure_remains_failed(tmp_path):
    with stage_logging(tmp_path, "find_latent") as session:
        run_dir = session.run_dir
        with pytest.raises(RuntimeError, match="nested failure"):
            with stage_logging(tmp_path, "find_latent"):
                raise RuntimeError("nested failure")

    manifest = _manifest(run_dir)
    assert manifest["status"] == "failed"
    assert manifest["stages"][0]["status"] == "failed"
    assert manifest["stages"][0]["error_message"] == "nested failure"


def test_trait_failure_has_traceback_and_marks_partial_run(tmp_path, capsys):
    logger = logging.getLogger("gsMap.tests.logging")

    def fail_trait():
        with stage_logging(tmp_path, "spatial_ldsc", trait="SCZ/test"):
            logger.info("trait-started")
            raise RuntimeError("synthetic trait failure")

    with stage_logging(tmp_path, "spatial_ldsc") as session:
        run_dir = session.run_dir
        with pytest.raises(RuntimeError, match="synthetic trait failure"):
            fail_trait()
        logger.info("continued-after-trait")

    trait_log = run_dir / "03_spatial_ldsc" / "SCZ_test.log"
    trait_text = trait_log.read_text()
    assert "synthetic trait failure" in trait_text
    assert "Traceback (most recent call last)" in trait_text
    err = capsys.readouterr().err
    assert "Traceback (most recent call last)" not in err
    assert "trait=SCZ_test failed" in err
    assert str(trait_log) in err

    manifest = _manifest(run_dir)
    assert manifest["status"] == "partial_failure"
    statuses = {(item["stage"], item["trait"]): item["status"] for item in manifest["stages"]}
    assert statuses[("spatial_ldsc", None)] == "complete"
    assert statuses[("spatial_ldsc", "SCZ_test")] == "failed"


def test_trait_completion_is_unambiguous_in_parent_and_trait_logs(tmp_path, capsys):
    logger = logging.getLogger("gsMap.tests.logging")

    with stage_logging(tmp_path, "spatial_ldsc") as session:
        run_dir = session.run_dir
        with stage_logging(tmp_path, "spatial_ldsc", trait="SCZ/test"):
            logger.info("trait-finished")

    parent_text = (run_dir / "03_spatial_ldsc.log").read_text()
    trait_text = (run_dir / "03_spatial_ldsc" / "SCZ_test.log").read_text()
    completion = "Stage spatial_ldsc trait=SCZ_test completed in"
    assert completion in parent_text
    assert completion in trait_text
    assert "Stage spatial_ldsc trait=SCZ_test started | run_id=" in trait_text
    assert "Stage resource summary | stage=spatial_ldsc trait=SCZ_test" in parent_text
    assert "Stage spatial_ldsc completed in" in parent_text
    console = capsys.readouterr().out
    assert "SCZ_test" not in console
    assert "RssAnon" not in console
    summaries = [line for line in console.splitlines() if "peak RSS:" in line]
    assert len(summaries) == 1
    assert "Stage spatial_ldsc completed in" in summaries[0]
    assert "CPU:" in summaries[0]
    latest_trait = tmp_path / "logs" / "latest" / "03_spatial_ldsc" / "SCZ_test.log"
    assert latest_trait.resolve() == run_dir / "03_spatial_ldsc" / "SCZ_test.log"


def test_decorator_records_redacted_config_and_creates_unique_runs(tmp_path):
    @logged_stage("report")
    def sample_stage(config):
        logging.getLogger("gsMap.tests.logging").info("decorated-call")
        return "done"

    config = SimpleNamespace(
        project_dir=tmp_path,
        to_dict_with_paths_as_strings=lambda: {
            "project_dir": str(tmp_path),
            "api_token": "do-not-write-this",
        },
    )

    assert sample_stage(config) == "done"
    assert sample_stage(config) == "done"

    run_dirs = _run_directories(tmp_path)
    assert len(run_dirs) == 2
    assert run_dirs[0].name != run_dirs[1].name
    for run_dir in run_dirs:
        manifest = _manifest(run_dir)
        assert manifest["status"] == "complete"
        assert manifest["resolved_config"]["api_token"] == "<redacted>"
        assert manifest["stage_configs"]["report"]["api_token"] == "<redacted>"
        assert "do-not-write-this" not in (run_dir / "05_report.log").read_text()


def test_latest_pointer_tracks_last_run(tmp_path):
    with stage_logging(tmp_path, "format_sumstats"):
        pass
    first_run = _run_directories(tmp_path)[0]

    with stage_logging(tmp_path, "format_sumstats") as session:
        second_run = session.run_dir

    latest = json.loads((tmp_path / "logs" / "latest.json").read_text())
    assert first_run != second_run
    assert latest["run_dir"] == str(second_run)
    assert latest["status"] == "complete"
    assert (tmp_path / "logs" / "latest" / "run_manifest.json").resolve() == (
        second_run / "run_manifest.json"
    )


def test_log_index_can_be_rebuilt_from_immutable_manifests(tmp_path):
    with stage_logging(tmp_path, "spatial_ldsc", trait="SCZ") as session:
        run_dir = session.run_dir

    latest_log = tmp_path / "logs" / "latest" / "03_spatial_ldsc" / "SCZ.log"
    latest_manifest = latest_log.with_suffix(".manifest.json")
    latest_log.unlink()
    latest_manifest.unlink()

    rebuilt = rebuild_log_index(tmp_path)

    assert rebuilt["spatial_ldsc/SCZ"] == str(latest_log)
    assert latest_log.resolve() == run_dir / "03_spatial_ldsc" / "SCZ.log"
    assert latest_manifest.resolve() == run_dir / "run_manifest.json"


def test_run_directory_name_infers_single_trait(tmp_path):
    config = SimpleNamespace(project_dir=tmp_path, trait_name="SCZ/test")

    with stage_logging(config, "spatial_ldsc") as session:
        run_dir = session.run_dir

    assert "__spatial_ldsc__SCZ_test__" in run_dir.name


def test_manifest_redacts_sensitive_command_line_values(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gsmap",
            "quick-mode",
            "--api-token",
            "plain-secret",
            "--password=inline-secret",
            "--spatial-key",
            "spatial",
        ],
    )

    with stage_logging(tmp_path, "quick_mode") as session:
        run_dir = session.run_dir

    manifest = _manifest(run_dir)
    assert manifest["argv"] == [
        "gsmap",
        "quick-mode",
        "--api-token",
        "<redacted>",
        "--password=<redacted>",
        "--spatial-key",
        "spatial",
    ]
    assert "plain-secret" not in json.dumps(manifest)
    assert "inline-secret" not in json.dumps(manifest)
