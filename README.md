# evalgate

**A minimal eval harness for agents — because you can't ship non-deterministic software on vibes.**

[![tests](https://github.com/vmagapu/evalgate/actions/workflows/ci.yml/badge.svg)](https://github.com/vmagapu/evalgate/actions)

Traditional software ships behind tests that pass or fail. Agentic software has a harder problem: outputs vary, "correct" has gradations, and the thing doing the grading may itself be a model with opinions. I ran this problem at organizational scale — evaluation gates in CI across a 150+ engineer organization — and I run it solo today at [MoneyCompass](https://getmoneycompass.com). This repo is the smallest honest version of that machinery.

Four pieces, in the order you should adopt them:

### 1. Judges — prefer boring, measure the interesting
```python
from evalgate.judges import NumericTolerance, LLMJudge

judge = NumericTolerance(rel_tol=1e-4)   # deterministic where the task allows
judge = LLMJudge(my_completion_fn)       # model-graded where it doesn't
```
Deterministic judges (`ExactMatch`, `MustContain`, `NumericTolerance`) cover more than you'd think. The `LLMJudge` is model-agnostic — pass any `(prompt) -> str` — and **fails closed**: an unparseable judge response scores 0, because a measurement that didn't happen is not a pass.

### 2. Calibration — measure your measuring instrument
```python
from evalgate.calibration import calibrate, load_labeled

cal = calibrate(judge, load_labeled("labels.jsonl"))
print(cal.summary())
# n=200  agreement=94.5%  kappa=0.873  false_pass=3.1%  false_fail=4.2%
```
An LLM judge's scores mean nothing until you've checked them against human labels on *your* task distribution. `calibrate` reports raw agreement, **Cohen's kappa** (a judge that passes everything scores kappa = 0, exposed instantly), and — separately — the **false-pass rate**, because a judge that waves bad outputs through is the one that hurts you in production. Re-calibrate whenever the judge model or prompt changes.

### 3. Blinded A/B — because judges have position bias
```python
from evalgate.ab import compare

result = compare(agent_v1, agent_v2, cases, comparator, seed=7)
print(result.summary())
# n=120  A wins=41  B wins=68  ties=11  B preference=62.4%  p=0.0087
```
Candidates are anonymized and presentation order is randomized per case (seeded — the whole comparison reproduces exactly). Verdicts are un-flipped afterward, and an exact two-sided sign test tells you whether the preference is signal or noise.

### 4. The gate — ship/no-ship in CI
```python
from evalgate import gate
from evalgate.runner import run_suite

report = run_suite(agent, cases, judge)
result = gate.check(report, gate.load_baseline("baseline.json"))
print(result.summary())
raise SystemExit(0 if result.passed else 1)
```
The gate compares a run against a committed baseline and fails on: mean-score drops beyond tolerance, **per-tag drops** (regressions hide inside healthy aggregates), and any case that flips pass→fail — which catches the change that breaks ten cases while fixing ten others, invisible to the mean. Baselines are plain JSON; commit them next to the code they measure.

## Install

```bash
pip install git+https://github.com/vmagapu/evalgate        # zero dependencies
pip install "evalgate[anthropic] @ git+https://github.com/vmagapu/evalgate"  # + Claude judge
```

Cases are JSONL: `{"id": "refi-1", "input": "...", "reference": "...", "tags": ["loans"]}`.

## Design notes

- **Zero runtime dependencies.** The harness must be more stable than the thing it measures.
- **Agent crashes score 0 and are recorded** — a crashing agent is a failing agent, not a skipped measurement.
- **Everything is reproducible**: seeded randomization, exact statistics (no approximations that vary by platform), plain-JSON artifacts.
- **Small on purpose.** The hard part of evals isn't framework code — it's writing cases that represent reality, labeling enough of them to trust your judge, and having the discipline to let a red gate stop a ship. The framework should be small enough to disappear.

Sibling repo: [finance-engines-mcp](https://github.com/vmagapu/finance-engines-mcp) — the other half of the same thesis: the model gets judgment; deterministic code gets the arithmetic; and both get measured.

— [Vish Magapu](https://vmagapu.github.io) · MIT
