# tincast

Timed Influence Nets (TINs) with CAST logic: forward simulation, time-varying influence,
state persistence, and exact belief revision from evidence.

## Layout

| Module | Responsibility |
|---|---|
| `aggregation` | `Aggregator` strategy; `CastAggregator` (Chang 1994 / Haider & Levis 2008) |
| `influence` | `InfluenceProfile` hierarchy: constant, exponential decay, saturating rise, piecewise, custom |
| `model` | `TIN`, `EventNode`, `ActionNode`, `Arc`, `Interval`, `Persistence` |
| `mechanism` | `Mechanism`: the one place where arcs become probabilities (shared by simulator and inference) |
| `simulation` | `Simulator`: forward propagation (parents assumed independent) |
| `inference` | `ExactInference`: time-sliced Bayesian network + variable elimination, hard evidence |
| `io`, `cli`, `plotting` | JSON/YAML, command line, matplotlib |

## Installation

Python 3.9 or newer. Create a virtual environment and install the dependencies from `requirements.txt`
(core: `numpy`; optional: `pyyaml` for YAML models, `matplotlib` for plots; development: `pytest`, `ruff`, `mypy`).

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

With [uv](https://docs.astral.sh/uv/) (a `uv venv` environment has no `pip`):

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

Optionally install the package itself, which also provides a `tincast` command: `pip install -e ".[dev]"`
(or `uv pip install -e ".[dev]"`). `pyproject.toml` is the source of truth for dependencies.

## Quick start

```python
from tincast import TIN, Simulator, ExactInference, ExponentialDecay

tin = TIN()
tin.add_action("strike", [(1, 4)])
tin.add_event("effect", baseline=0.2, persistence=0.5)  # keeps its state half the time
tin.connect("strike", "effect", h=0.8, delay=1, profile=ExponentialDecay(rate=0.1))  # influence fades

forward = Simulator(tin).run(steps=8)  # P(effect) over time
posterior = ExactInference(tin, steps=8).posterior([("effect", 5, True)])
print(posterior.evidence_likelihood, posterior["strike"])
```

Command line: see [Command line](#command-line) below.

## Command line

Run it from the repository root, either as a module or, after `pip install -e .`, as `tincast`:

```bash
python -m tincast examples/example_dynamic.json --steps 14
```

Without `--observe` it simulates forward and prints one CSV row per time step (the probability that each node is true).
With `--observe` it computes exact posteriors given hard evidence; `P(observations)` goes to stderr.

```bash
python -m tincast examples/example_dynamic.json --steps 14 --observe Objective_secured@12=1
```

| Option | Meaning |
|---|---|
| `model` | JSON or YAML model file (YAML needs `pyyaml`) |
| `--steps N` | last time step (default 20) |
| `--observe NODE@T=1\|0` | hard observation at one time step; repeatable |
| `--nodes A B ...` | restrict the output and the plot to these nodes |
| `--format csv\|json\|yaml` | output format on stdout or in the file (default `csv`; `yaml` needs `pyyaml`) |
| `-o PATH`, `--output PATH` | write the result to a file instead of stdout; without `--format` the extension decides (`.json`, `.yaml`, `.yml`, otherwise CSV) |
| `--csv PATH` | write CSV to a file (same as `--format csv -o PATH`; cannot be combined with `--output` or another `--format`) |
| `--plot PATH` | write a PNG plot (needs `matplotlib`) |
| `--mermaid PATH`, `--drawio PATH` | write a structure diagram (`.mmd`/`.md`, `.drawio`) |
| `--direction LR\|TB\|RL\|BT` | diagram flow direction (default `LR`) |
| `--diagram-only` | write the diagrams and skip the evaluation |
| `--max-parents N` | exact-enumeration limit per node (default 16) |

The exit status is 0 on success and 2 on a model or evidence error (the message is printed to stderr).
`python -m tincast --help` lists all options.

### Structured output: JSON and YAML

`--format json` and `--format yaml` print one document that machines and agents can parse, instead of CSV rows:

```bash
python -m tincast examples/example_dynamic.json --steps 2 --format yaml
```

```yaml
kind: simulation
times: [0, 1, 2]
nodes: [Supply_open, Morale_high, Objective_secured, Air_support, Disrupt_supply]
probabilities:
  Supply_open: [0.3, 0.3, 0.3]
  Morale_high: [0.60529986053, 0.60529986053, 0.60529986053]
  Objective_secured: [0.522384937238, 0.522384937238, 0.522384937238]
  Air_support: [0.0, 0.0, 1.0]
  Disrupt_supply: [0.0, 0.0, 0.0]
initial: {Supply_open: 0.3, Morale_high: 0.60529986053, Objective_secured: 0.522384937238, Air_support: 0.0, Disrupt_supply: 0.0}
```

| Key | Present in | Meaning |
|---|---|---|
| `kind` | always | `simulation` (forward run) or `posterior` (with `--observe`) |
| `times` | always | time steps `0 .. steps` |
| `nodes` | always | node names, in file order (events, then actions) |
| `probabilities` | always | `{node: [P(true) at each time step]}`, rounded to 12 decimals |
| `initial` | `simulation` | steady state before `t = 0` with every action off |
| `evidence_likelihood` | `posterior` | `P(observations)` under the model |
| `observations` | `posterior` | the evidence, as `{node, t, value}` entries |

With evidence, `P(observations)` is in the document and is not also printed to stderr (that line is CSV-only).
Write to a file with `-o`; the format follows the extension:

```bash
python -m tincast examples/example_dynamic.json --steps 14 --observe Objective_secured@12=1 -o result.json
```

The same data is available from Python: `Simulator(tin).run(10).to_dict()` and `Posterior.to_dict()` return the dictionary
shown above (full precision unless `precision=` is given). Note that `--nodes` restricts posteriors and plots, but a forward
simulation always reports every node.

## Model files: JSON and YAML

Models load from `.json`, `.yaml` or `.yml` (YAML needs `pip install pyyaml`). Both forms have the same schema, and
`g`, `delay`, `profile` and `persistence` are optional. `examples/example_dynamic.json`,
`examples/example_idle_drift.yaml` and `examples/example_g_cases.yaml` are the shipped cases.

```yaml
nodes:
  - name: Monitoring_ok
    baseline: 0.8
  - name: Outage
    baseline: 0.05
actions:
  - name: Traffic_spike
    schedule: [[8, 12]]          # [start, end); [8, null] means "forever"
arcs:
  - {parent: Traffic_spike, child: Outage, h: 0.7, delay: 1}
  - parent: Monitoring_ok
    child: Outage
    h: -0.4
    g: 0.3                       # effect of the parent being FALSE
    profile: {type: exponential_decay, rate: 0.3, start: 0}
```

`python -m tincast examples/example_idle_drift.yaml --steps 12` runs it. With all actions off (`t < 8`) `Outage` falls from
0.091 to 0.055 because the profile fades both `h` and `g`; with the profile removed it stays at 0.091.

## Using `g`: catalogue of cases

Each arc has two strengths: `h` (parent true) and `g` (parent false, default 0).
`examples/example_g_cases.yaml` collects every way to use `g`; run it with
`python -m tincast examples/example_g_cases.yaml --steps 12`. The child baseline is 0.3 and the parent `P` is true half the time.

| Child | `(h, g)` | Reading | P(c given P) | P(c given not P) |
|---|---|---|---|---|
| `A_h_only` | `(+0.7, 0)` | only presence counts (default) | 0.790 | 0.300 |
| `B_enabler` | `(+0.7, -0.5)` | present promotes, absent inhibits | 0.790 | 0.150 |
| `C_safeguard` | `(-0.5, +0.4)` | present protects, absent exposes | 0.150 | 0.580 |
| `D_both_promote` | `(+0.7, +0.3)` | either state promotes, presence more | 0.790 | 0.510 |
| `E_both_inhibit` | `(-0.6, -0.3)` | either state inhibits, presence more | 0.120 | 0.210 |
| `F_absence_only` | `(0, +0.6)` | only the absence of `P` matters | 0.300 | 0.720 |

* **Two parents** (`Either_g0` vs `Both_needed`): a negative `g` on both arcs makes the absence of each parent pull the child down.
  One true and one false parent still gives exactly the baseline, because `+0.8` and `-0.8` cancel in the CAST netting step, so the
  requirement is soft, not a Boolean AND.
* **Action arc with `g`** (`Service_g`): identical to `g = 0` while the action is on; the only difference is the resting level
  (0.21 instead of 0.30), before the action and after it ends. The baseline is no longer the "nothing happens" probability.
* **Fading profile** (`G_fading`): the profile multiplies `g` too, so an idle system drifts (see above).
* **One parent only:** `g` can be traded for a different baseline and `h`. Its real gain is with two or more parents.

Figures: `docs/figures/fig_g_patterns.png`, `fig_g_two_parents.png`, `fig_g_dynamics.png`, regenerated by
`python docs/make_g_figures.py` (needs matplotlib and pyyaml). The tutorial discusses all of it in Section "A catalogue of g cases".

## Structure diagrams (Mermaid and draw.io)

```python
from tincast import TIN, MermaidExporter, DrawioExporter
tin = TIN.load("examples/example_dynamic.json")
MermaidExporter(direction="LR").save(tin, "net.mmd")      # ".md" gives a fenced block
DrawioExporter(direction="TB").save(tin, "net.drawio")    # open in diagrams.net
```

CLI: `python -m tincast model.json --diagram-only --mermaid net.mmd --drawio net.drawio`.
Positive arcs end in an arrowhead (green), negative arcs in a circle (red), inert arcs are grey and dotted.
The Mermaid output was rendered with `mmdc`; the draw.io XML was only checked for well-formedness.

## Semantics added in this version

**Time-varying influence.** `h` and `g` of an arc are multiplied by `profile.factor(t)`, where `t` is the
evaluation time of the child. `ExponentialDecay(rate, start)` gives `exp(-rate*(t-start))`, the form reported by
Zaidi, Levis and Papantoni-Kazakos (2009).

**Persistence.** `Persistence(on, off)`: if the node was true it stays true with probability `on` (otherwise it is
recomputed by CAST from its parents); if false it stays false with probability `off`. `on = off = 0` is the plain
memoryless TIN. The initial state (before `t = 0`) is the fixed point of these dynamics evaluated with every action off and every profile at its `t = 0` factor.
This is the package's own definition; the DIN paper's parameterisation was not available.

**An idle system stays idle only when profiles are constant.** The resting state is computed once, at `t = 0`. If an arc has a
non-constant profile and its strength is active while nothing is happening (`g != 0`, or `h != 0` from a parent whose resting
probability is above zero), the child keeps moving as the profile changes, even though no action fires. That is what the
model says, not a numerical artefact. Check it by simulating with all actions off; see `examples/example_idle_drift.yaml`.

## Known limits

* Hard evidence only, applied to a single time step.
* `Simulator` assumes independent parents; `ExactInference` does not. For asymmetric persistence the simulator is
  also approximate.
* Actions are independent per time step; non-action roots are static latent variables.
* Exact inference is exponential in the worst case; each node enumerates `2**parents` table entries.
* CAST outputs are not true conditional probabilities (see the critique cited in the project notes); posteriors apply
  Bayes' rule mechanically to them.

## Development

Install the dependencies first (see [Installation](#installation)), then run everything from the repository root.

Run all tests (unit tests in `tests/` plus the doctests in `tincast/`; the options are set in `pyproject.toml`):

```bash
python3 -m pytest
```

Run a subset:

```bash
python3 -m pytest tests/test_simulation.py
python3 -m pytest -k g_catalogue
```

The CLI test and the YAML example tests need `matplotlib` and `pyyaml`; without `pyyaml` the YAML tests are skipped, and
without `matplotlib` the CLI plot test fails. Lint and type checks:

```bash
ruff check .
mypy tincast
```

Docstrings follow the NumPy style. The figures of the "g catalogue" are regenerated with `python docs/make_g_figures.py`.

## License

MIT, see [LICENSE](LICENSE).
