from deltaftscan import __version__
from deltaftscan.cli import main


def test_version():
    assert __version__


def test_cli_help_runs(capsys):
    assert main([]) == 0
    assert "ftscan" in capsys.readouterr().out
