import pytest

from bfcv.cli import COMMANDS, main


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_stub_commands_report_not_implemented(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([command, "baseline"]) == 1
    assert f"bfcv {command}: not implemented yet (config=baseline)" in capsys.readouterr().err


def test_missing_config_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["run"])
    assert exc.value.code == 2


def test_unknown_command_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["train", "baseline"])
    assert exc.value.code == 2
