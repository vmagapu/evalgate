# evalgate

**A minimal eval harness for agents — because you can't ship non-deterministic software on vibes.**

[![tests](https://github.com/vmagapu/evalgate/actions/workflows/ci.yml/badge.svg)](https://github.com/vmagapu/evalgate/actions)

Traditional software ships behind tests that pass or fail. Agentic software has a harder problem: outputs vary, "correct" has gradations, and the thing doing the grading may itself be a model with opinions. I ran this problem at organizational scale — evaluation gates in CI across a 150+ engineer organization — and I run it solo today at [MoneyCompass](https://getmoneycompass.com). This repo is the smallest honest version of that machinery.

## Quick start

An agent is a Python function that takes a case and returns text. Cases are JSONL:

```json
{"id": "refund-1", "input": "Can I return an opened box?", "reference": ["30 days", "receipt"], "tags": ["refunds"]}
```

```bash
evalgate run --agent my_app:answer --cases cases.jsonl --judge contains   # 5 runs per case, saved to run.json
evalgate record run.json                                                  # accept it as baseline.json, and commit that
evalgate check run.json                                                   # in CI, after a new run
```

### 1. The gate — pass, fail, or cannot tell

An agent can answer the same question differently each time. Run each case once, and an unlucky answer looks like a regression. So evalgate runs each case several times, compares pass rates, and asks whether the change is bigger than luck would explain:

```
GATE CANNOT TELL
  change in pass rate: -4.0% (95% interval -8.9% to +0.9%, 20 cases)
  - the drop could be more or less than the 5% tolerance. The change is so close to the tolerance that more data is unlikely to settle it. Decide by hand.
```

| Exit code | Meaning |
|---|---|
| 0 | **Pass.** The agent is not meaningfully worse |
| 1 | **Fail.** It is worse, and the output says where |
| 2 | **Not measured.** The judge broke, or a file could not be read |
| 3 | **Cannot tell.** Blocks by default. `--allow-cannot-tell` lets it through |

Some things block however healthy the average looks:
- A case that passed every baseline run and now fails every run.
- Any failed run of a case tagged `critical`.
- A proven drop in one tag. Regressions hide inside averages.
- A case that was removed, or whose input or reference changed, until you record the baseline again.

**How many cases do you need?** In [a simulation](specs/spikes/0001-repeated-runs.py) with an invented mix of flaky cases, an unchanged agent passed 53% of the time with 50 cases and 5 runs, 80% with 50 cases and 10 runs, and 84% with 100 cases and 5 runs. The rest were "cannot tell". Suites with fewer than 10 cases always are.

### 2. Judges — prefer boring, measure the interesting

`exact`, `contains` and `numeric` are plain code, and cover more than you'd think. Use a model where they don't fit:

```python
from evalgate.judges import LLMJudge

judge = LLMJudge(my_completion_fn, model="my-model-2026-01", pass_mark=0.8)   # then: --judge my_app:judge
```

Any `(prompt) -> str` works. Each judge has its own pass mark, and `contains` passes only when every fact is present. A judge that errors or replies with nonsense stops the verdict. It is never counted against the agent.

### 3. Calibration — measure your measuring instrument

```bash
evalgate calibrate --judge my_app:judge --labels labels.jsonl
evalgate check run.json --calibration calibration.json
```

A model used as a judge cannot gate until you have checked it against human labels, for exactly that model, prompt and pass mark. What decides is the **false-pass rate**, because a judge that waves bad answers through is the one that hurts you. Its 95% upper bound must be 10% or less, which takes at least 29 examples that a person failed. The report also shows agreement and Cohen's kappa, which is 0 for a judge that passes everything.

Labels are JSONL: `{"case": {"id": "...", "input": "...", "reference": "..."}, "output": "...", "human_pass": false}`.

### 4. Replay — change the judge without paying for the agent

```bash
evalgate replay run.json --cases cases.jsonl --judge my_app:new_judge
```

A saved run keeps every output, so you can judge it again with no agent calls. Replay refuses outputs whose question has changed since.

### 5. Blinded A/B — because judges have position bias

```python
from evalgate.ab import compare

result = compare(agent_v1, agent_v2, cases, comparator, seed=7)
print(result.summary())
```

Candidates are anonymized and presentation order is randomized per case (seeded, so the comparison reproduces). An exact two-sided sign test tells you whether the preference is signal or noise.

## Install

```bash
pip install git+https://github.com/vmagapu/evalgate        # zero dependencies
pip install "evalgate[anthropic] @ git+https://github.com/vmagapu/evalgate"  # + Claude judge
```

### Moving from v0.1

- v0.1 baselines still load, as a single run. Record a new one to get the full checks.
- `gate.check` compares pass rates, not mean scores, and the default tolerance is 0.05 instead of 0.02.
- `Report.save` now saves the whole run. Use `gate.record` to write a baseline.
- `LLMJudge` needs `model=`. A custom judge needs `pass_mark`, and `deterministic = True` if it is plain code.
- `MustContain` used to pass an answer with half the facts. It now needs all of them, unless you set `pass_mark`.

## Design notes

- **Zero runtime dependencies.** The harness must be more stable than the thing it measures.
- **Agent crashes score 0 and are recorded** — a crashing agent is a failing agent, not a skipped measurement.
- **Reproducible verdicts**: the same saved run and baseline always give the same answer, and every file is plain JSON.
- **Runs of one case are not separate evidence.** The interval is taken over cases, so 100 runs of 10 cases is still 10 cases.
- **Small on purpose.** The hard part of evals isn't framework code — it's writing cases that represent reality, labeling enough of them to trust your judge, and having the discipline to let a red gate stop a ship. The framework should be small enough to disappear.

Sibling repo: [finance-engines-mcp](https://github.com/vmagapu/finance-engines-mcp) — the other half of the same thesis: the model gets judgment; deterministic code gets the arithmetic; and both get measured.

— [Vish Magapu](https://vmagapu.github.io) · MIT
