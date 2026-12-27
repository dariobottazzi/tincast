import argparse

import pytest

from tincast.cli import main, parse_observation


def test_parse_observation():
    assert parse_observation("B@4=true") == ("B", 4, True)
    assert parse_observation("Node_x@0=0").value is False
    for bad in ("B4=1", "B@x=1", "B@4=maybe"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_observation(bad)


def test_simulate_to_stdout(examples_dir, capsys):
    assert main([str(examples_dir / "example_tin.json"), "--steps", "3"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("t,Supply_route_open") and len(lines) == 5


def test_posterior_and_outputs(examples_dir, tmp_path, capsys):
    csv, png = tmp_path / "o.csv", tmp_path / "o.png"
    code = main(
        [
            str(examples_dir / "example_dynamic.json"),
            "--steps",
            "10",
            "--observe",
            "Morale_high@6=1",
            "--nodes",
            "Supply_open",
            "Morale_high",
            "--csv",
            str(csv),
            "--plot",
            str(png),
        ]
    )
    assert code == 0
    assert "P(observations)" in capsys.readouterr().err
    assert csv.read_text().startswith("t,Supply_open,Morale_high") and png.stat().st_size > 0


def test_error_exit_codes(tmp_path, examples_dir, capsys):
    assert main([str(tmp_path / "missing.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text('{"arcs": [{"parent": "A"}]}')
    assert main([str(bad)]) == 2
    assert main([str(examples_dir / "example_tin.json"), "--observe", "Nope@1=1"]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_diagrams(tmp_path):
    import json

    from tincast.cli import main

    model = tmp_path / "m.json"
    model.write_text(
        json.dumps(
            {
                "nodes": [{"name": "B", "baseline": 0.2}],
                "actions": [{"name": "A", "schedule": [[0, None]]}],
                "arcs": [{"parent": "A", "child": "B", "h": 0.5}],
            }
        )
    )
    mmd, dio = tmp_path / "m.mmd", tmp_path / "m.drawio"
    code = main(
        [str(model), "--mermaid", str(mmd), "--drawio", str(dio), "--direction", "TB", "--diagram-only"]
    )
    assert code == 0
    assert mmd.read_text().startswith("flowchart TB")
    assert dio.read_text().startswith("<mxfile")
