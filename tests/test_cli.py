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


# -- structured output: --format json|yaml and -o/--output -----------------------------------
import json  # noqa: E402


def _run_json(examples_dir, capsys, *extra, model="example_dynamic.json"):
    assert main([str(examples_dir / model), *extra, "--format", "json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_json_simulation_document(examples_dir, capsys):
    doc = _run_json(examples_dir, capsys, "--steps", "4")
    assert list(doc) == ["kind", "times", "nodes", "probabilities", "initial"]
    assert doc["kind"] == "simulation" and doc["times"] == [0, 1, 2, 3, 4]
    assert set(doc["probabilities"]) == set(doc["nodes"]) == set(doc["initial"])
    assert all(len(series) == 5 for series in doc["probabilities"].values())
    assert all(0.0 <= v <= 1.0 for series in doc["probabilities"].values() for v in series)


def test_json_matches_csv(examples_dir, capsys):
    assert main([str(examples_dir / "example_dynamic.json"), "--steps", "3"]) == 0
    rows = [line.split(",") for line in capsys.readouterr().out.strip().splitlines()]
    doc = _run_json(examples_dir, capsys, "--steps", "3")
    for j, name in enumerate(rows[0][1:], start=1):
        assert doc["probabilities"][name] == pytest.approx([float(r[j]) for r in rows[1:]], abs=1e-6)


def test_json_posterior_document(examples_dir, capsys):
    doc = _run_json(
        examples_dir, capsys, "--steps", "6", "--observe", "Morale_high@4=1", "--observe", "Supply_open@2=0"
    )
    captured_err = capsys.readouterr().err
    assert doc["kind"] == "posterior" and 0.0 < doc["evidence_likelihood"] < 1.0
    assert doc["observations"] == [
        {"node": "Morale_high", "t": 4, "value": True},
        {"node": "Supply_open", "t": 2, "value": False},
    ]
    assert doc["probabilities"]["Morale_high"][4] == 1.0
    assert "initial" not in doc and "P(observations)" not in captured_err  # likelihood is in the document


def test_csv_posterior_still_reports_likelihood_on_stderr(examples_dir, capsys):
    model = str(examples_dir / "example_dynamic.json")
    assert main([model, "--steps", "6", "--observe", "Morale_high@4=1"]) == 0
    assert "P(observations)" in capsys.readouterr().err


def test_yaml_equals_json(examples_dir, capsys):
    yaml = pytest.importorskip("yaml")
    args = ["--steps", "5", "--observe", "Morale_high@3=1"]
    as_json = _run_json(examples_dir, capsys, *args)
    assert main([str(examples_dir / "example_dynamic.json"), *args, "--format", "yaml"]) == 0
    assert yaml.safe_load(capsys.readouterr().out) == as_json


def test_output_file_format_follows_extension(examples_dir, tmp_path, capsys):
    yaml = pytest.importorskip("yaml")
    model = str(examples_dir / "example_dynamic.json")
    for name in ("o.json", "o.yaml", "o.yml", "o.csv"):
        assert main([model, "--steps", "2", "-o", str(tmp_path / name)]) == 0
    assert capsys.readouterr().out == ""  # nothing on stdout when writing to a file
    assert json.loads((tmp_path / "o.json").read_text())["kind"] == "simulation"
    assert yaml.safe_load((tmp_path / "o.yaml").read_text())["kind"] == "simulation"
    assert (tmp_path / "o.yml").read_text() == (tmp_path / "o.yaml").read_text()
    assert (tmp_path / "o.csv").read_text().startswith("t,")


def test_format_overrides_extension(examples_dir, tmp_path):
    out = tmp_path / "result.txt"
    model = str(examples_dir / "example_dynamic.json")
    assert main([model, "--steps", "1", "--format", "json", "--output", str(out)]) == 0
    assert json.loads(out.read_text())["times"] == [0, 1]


def test_conflicting_output_options(examples_dir, tmp_path):
    model = str(examples_dir / "example_dynamic.json")
    with pytest.raises(SystemExit) as exc:
        main([model, "--csv", str(tmp_path / "a.csv"), "--output", str(tmp_path / "b.csv")])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main([model, "--csv", str(tmp_path / "a.csv"), "--format", "json"])
    assert exc.value.code == 2


def test_yaml_output_without_pyyaml(examples_dir, capsys, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "yaml", None)  # makes "import yaml" raise ImportError
    assert main([str(examples_dir / "example_dynamic.json"), "--steps", "1", "--format", "yaml"]) == 2
    assert "pyyaml" in capsys.readouterr().err
