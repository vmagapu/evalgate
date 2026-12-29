+++
id = "0001"
title = "evalgate v0.2: verdicts that separate a regression from noise"
tier = "T3"
+++

## Intent

A team wants CI to stop a worse agent and let an equally good one through. Today each case runs once, so luck looks like change. In our [simulation](spikes/0001-repeated-runs.py), v0.1 blocks an unchanged agent in about 8 of 10 runs with 20 cases. After this change the gate runs each case several times and answers pass, fail or "cannot tell", with the evidence. It works from the command line.

## Limits

- No runtime dependencies. Python 3.10 or later.
- The same saved outputs always give the same verdict.
- v0.1 baselines still load, as a single run.

## Assumptions

- Defaults are 5 runs per case and a tolerance of 0.05, up from 0.02. The old tolerance needs about 400 cases to pass an unchanged agent.
- The interval is a 95% t interval over the change in each case. In the simulation, a bootstrap was too narrow with 10 to 20 cases.
- "Cannot tell" blocks by default, and a flag allows it.
- Fewer than 10 cases is always "cannot tell".
- The agent is a Python function, named as `module:function`. Settings are command flags, not a config file.
- This repository adopts the playbook's risk-tier and spec check, pinned to a commit.

## Acceptance criteria

- AC1: The gate fails when the whole interval is worse than the tolerance, passes when the whole interval is within it, and otherwise says it cannot tell.
- AC2: "Cannot tell" estimates how many runs or cases would settle it.
- AC3: In a seeded simulation, an unchanged agent fails at most 5% of the time.
- AC4: A case that passed every baseline run and now fails every run blocks. So does any failed run of a case tagged `critical`.
- AC5: A tag blocks when its whole interval is worse than its tolerance. An unclear tag is only reported.
- AC6: Removing a case, or changing its input or reference, blocks until the baseline is recorded again.
- AC7: Each judge has its own pass mark. `MustContain` passes only when every fact is present.
- AC8: A judge that errors or returns nonsense stops the verdict. It is never counted as an agent failure or a tie.
- AC9: An LLM judge can gate only with a calibration for the same model, prompt and pass mark. The 95% upper bound on its false-pass rate must be 10% or less.
- AC10: `run`, `check`, `record`, `replay` and `calibrate` work as commands. Exit codes are 0 pass, 1 fail, 2 could not measure and 3 cannot tell.
- AC11: `replay` judges saved outputs without calling the agent, and refuses outputs whose case input has changed.

## Failure cases

- **The gate says "cannot tell" too often, and people switch it off.** About half of unchanged agents get this with 50 cases and 5 runs. The message must say what to add. Undo with the flag.
- **Five runs cost too much.** The run count is a flag, and replay makes judge changes free of agent calls.
- **Someone records a bad baseline.** The baseline is a file in the repository, so it shows in review.
- **Calibration takes work.** Even a perfect judge needs 29 examples that a person failed. Deterministic judges need none.

## Out of scope

Agent steps and tool calls, multi-turn cases, parallel runs, a GitHub Action, publishing to PyPI, and repeated runs in A/B comparison.
