from __future__ import annotations

import pytest

from tiiny_export import cli


COMMON = ["--model-type", "qwen3_0.6b"]


@pytest.mark.parametrize("command", [["export"], ["stage", "llm"]])
def test_run_args_work_on_both_sides_of_subcommand(command: list[str]) -> None:
    flags = ["--skip-postprocess", "--reuse-artifacts", "--stages", "llm"]
    for argv in (COMMON + flags + command, COMMON + command + flags):
        args = cli.build_parser().parse_args(argv)
        assert (args.skip_postprocess, args.reuse_artifacts, args.stages) == (True, True, "llm"), argv


def test_skip_stages_and_package_flags_before_subcommand() -> None:
    parse = cli.build_parser().parse_args
    assert parse(COMMON + ["--skip-stages", "llm", "export"]).skip_stages == "llm"
    assert parse(COMMON + ["--skip-postprocess", "package"]).skip_postprocess is True


def test_run_args_keep_defaults() -> None:
    for command in ([], ["export"], ["stage", "llm"], ["package"]):
        args = cli.build_parser().parse_args(COMMON + command)
        values = (args.skip_postprocess, args.reuse_artifacts, args.stages, args.skip_stages)
        assert values == (False, False, None, None), command


def test_stage_rejects_skip_stages(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.argv", ["tiiny-export", *COMMON, "--skip-stages", "llm", "stage", "llm"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--skip-stages cannot be used" in capsys.readouterr().err
