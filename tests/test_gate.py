"""The gate, one section per acceptance criterion of spec 0001. No model, no network."""

import json
import random
import re

import pytest

from evalgate import gate, stats
from evalgate.calibration import Calibration
from evalgate.cases import EvalCase
from evalgate.judges import ExactMatch, JudgeError, LLMJudge, NumericTolerance, identify
from evalgate.runner import run_suite


def report(passes, *, runs=5, tags=None, judge=None, reference="ok"):
    """A report where case k passes in passes[k] of its runs."""
    tags = tags or {}
    left = dict(passes)

    def agent(case):
        left[case.id] -= 1
        return reference if left[case.id] >= 0 else "wrong"

    cases = [EvalCase(k, f"question {k}", reference, tuple(tags.get(k, ()))) for k in passes]
    return run_suite(agent, cases, judge or ExactMatch(), runs)


@pytest.fixture
def check(tmp_path):
    def _check(now, before, config=gate.GateConfig(), calibration=None):
        gate.record(before, tmp_path / "baseline.json")
        return gate.check(now, gate.load_baseline(tmp_path / "baseline.json"), config, calibration)

    return _check


def suite(n, passes=5):
    return {f"c{i}": passes for i in range(n)}


# ---------- the statistics, against published tables ----------


@pytest.mark.parametrize("df, value", [(1, 12.706), (2, 4.303), (9, 2.262), (30, 2.042), (99, 1.984), (10**6, 1.961)])
def test_t_critical_matches_the_table(df, value):
    assert stats.t_critical(df) == pytest.approx(value, abs=0.001)


@pytest.mark.parametrize("hits, n, value", [(0, 28, 0.1015), (0, 29, 0.0981), (1, 10, 0.3942), (5, 5, 1.0), (0, 0, 1.0)])
def test_rate_upper_bound_matches_known_values(hits, n, value):
    assert stats.rate_upper_bound(hits, n) == pytest.approx(value, abs=0.0001)


# ---------- AC1 and AC2 ----------


def test_unchanged_agent_passes(check):  # proves: 0001-AC1
    result = check(report(suite(20)), report(suite(20)))
    assert result.outcome == gate.PASS and result.exit_code == 0


def test_clear_drop_fails(check):  # proves: 0001-AC1
    now = {k: (2 if i % 2 else 4) for i, k in enumerate(suite(20))}
    result = check(report(now), report(suite(20)))
    assert result.outcome == gate.FAIL
    assert result.overall.high < -0.05


def test_drop_that_may_be_luck_cannot_tell(check):  # proves: 0001-AC1
    now = suite(20) | {"c0": 2, "c1": 3}
    result = check(report(now), report(suite(20)))
    assert result.outcome == gate.CANNOT_TELL and result.exit_code == 3
    assert result.overall.low < -0.05 < result.overall.high


def test_a_drop_equal_to_the_tolerance_is_allowed(check):  # proves: 0001-AC1
    result = check(report(suite(20, 19), runs=20), report(suite(20, 20), runs=20))
    assert result.overall.mean == pytest.approx(-0.05)
    assert result.outcome == gate.PASS


def test_runs_of_one_case_are_not_counted_as_separate_evidence(check):
    # 10 cases, 100 runs each: one case collapsed. Pooled, 1,000 answers would look like certainty.
    now = suite(10, 100) | {"c0": 1}
    assert check(report(now, runs=100), report(suite(10, 100), runs=100)).outcome == gate.CANNOT_TELL


def test_fewer_than_ten_cases_cannot_tell(check):  # proves: 0001-AC2
    result = check(report(suite(9)), report(suite(9)))
    assert result.outcome == gate.CANNOT_TELL
    assert "about 10 cases" in result.unclear[0]


def test_following_the_advice_settles_it(check):  # proves: 0001-AC2
    def flaky(copies, times):
        before = {f"c{i}": 5 * times for i in range(20 * copies)}
        now = {k: (4 * times if i % 5 == 0 else 5 * times) for i, k in enumerate(before)}
        for i, k in enumerate(before):  # as many cases got luckier as unluckier
            if i % 5 == 1:
                before[k] = 4 * times
        return report(now, runs=5 * times), report(before, runs=5 * times)

    result = check(*flaky(1, 1))
    assert result.outcome == gate.CANNOT_TELL
    cases = int(re.search(r"about (\d+) cases", result.unclear[0])[1])
    assert int(re.search(r"about (\d+) runs per case", result.unclear[0])[1]) > 5
    copies = -(-cases // 20)
    assert 1 < copies < 5
    assert check(*flaky(copies, 1)).outcome == gate.PASS


# ---------- AC3 ----------


@pytest.mark.parametrize("n, runs", [(20, 5), (50, 5), (100, 5), (50, 10)])
def test_unchanged_agent_rarely_fails(n, runs, tmp_path):  # proves: 0001-AC3
    rng = random.Random(n * runs)
    failed = 0
    trials = 200
    for _ in range(trials):
        rate = {f"c{i}": 0.98 if rng.random() < 0.7 else rng.uniform(0.3, 0.95) for i in range(n)}
        tags = {k: ("even" if i % 2 else "odd",) for i, k in enumerate(rate)}

        def once():
            return report({k: sum(rng.random() < p for _ in range(runs)) for k, p in rate.items()}, runs=runs, tags=tags)

        before = once()
        cases = {
            k: gate.BaselineCase(tuple(r.score for r in rs), rs[0].tags, rs[0].input_hash, rs[0].reference_hash)
            for k, rs in before.by_case().items()
        }
        failed += gate.check(once(), gate.Baseline("exact_match", before.judge, cases)).outcome == gate.FAIL
    assert failed / trials <= 0.05


# ---------- AC4 ----------


def test_solid_case_that_now_always_fails_blocks(check):  # proves: 0001-AC4
    result = check(report(suite(200) | {"c7": 0}), report(suite(200)))
    assert result.outcome == gate.FAIL
    assert "c7" in result.failures[0]


def test_solid_case_that_fails_once_does_not_block(check):  # proves: 0001-AC4
    assert check(report(suite(200) | {"c7": 4}), report(suite(200))).outcome == gate.PASS


def test_critical_case_blocks_on_one_failed_run(check):  # proves: 0001-AC4
    tags = {"c7": ("critical",)}
    result = check(report(suite(200) | {"c7": 4}, tags=tags), report(suite(200), tags=tags))
    assert result.outcome == gate.FAIL
    assert "critical case 'c7' failed 1 of 5 runs" in result.failures[0]


def test_removing_the_critical_tag_does_not_remove_the_check(check):  # proves: 0001-AC4
    result = check(report(suite(200) | {"c7": 4}), report(suite(200), tags={"c7": ("critical",)}))
    assert result.outcome == gate.FAIL


def test_new_critical_case_is_enforced_without_a_baseline(check):  # proves: 0001-AC4
    now = report(suite(20) | {"new": 4}, tags={"new": ("critical",)})
    result = check(now, report(suite(20)))
    assert result.outcome == gate.FAIL
    assert "new" in result.notes[0]


# ---------- AC5 ----------


def _tagged(passes):
    tags = {f"c{i}": ("refunds",) for i in range(20)}
    return report(passes, tags=tags)


def test_tag_drop_blocks_inside_a_healthy_average(check):  # proves: 0001-AC5
    now = suite(400) | {f"c{i}": 3 for i in range(20)}
    result = check(_tagged(now), _tagged(suite(400)))
    assert result.overall.low > -0.05  # the average alone would have passed
    assert result.outcome == gate.FAIL
    assert "tag 'refunds' dropped" in result.failures[0]


def test_unclear_tag_is_reported_and_does_not_block(check):  # proves: 0001-AC5
    result = check(_tagged(suite(400) | {"c0": 2, "c1": 3}), _tagged(suite(400)))
    assert result.outcome == gate.PASS
    assert "tag 'refunds' is unclear" in result.notes[0]


# ---------- AC6 ----------


def test_removing_a_failing_case_blocks(check):  # proves: 0001-AC6
    result = check(report(suite(20)), report(suite(20) | {"bad": 0}, tags={"bad": ("only-here",)}))
    assert result.outcome == gate.FAIL
    assert "removed since the baseline: bad" in result.failures[0]


@pytest.mark.parametrize("field, value", [("input", "easier"), ("reference", "easier")])
def test_changing_a_case_blocks(check, field, value):  # proves: 0001-AC6
    cases = [EvalCase(f"c{i}", "q", "ok") for i in range(20)]
    changed = [EvalCase("c0", **{"input": "q", "reference": "ok", field: value}), *cases[1:]]

    def right(case):
        return case.reference

    result = check(run_suite(right, changed, ExactMatch()), run_suite(right, cases, ExactMatch()))
    assert result.outcome == gate.FAIL
    assert "input or reference changed since the baseline: c0" in result.failures[0]


# ---------- AC8 and AC9: judges that cannot be trusted ----------


def _llm(answer='{"score": 1.0}', **settings):
    return LLMJudge(lambda prompt: answer, **{"model": "m1", **settings})


def _calibration(judge, false_passes=0, true_fails=29):
    return Calibration(identify(judge), 50, true_fails, false_passes, 0)


def test_judge_failure_gives_no_verdict(check):  # proves: 0001-AC8
    good, bad = report(suite(20), judge=_llm()), report(suite(20), judge=_llm("looks fine to me"))
    assert bad.errors == 0 and len(bad.judge_errors) == 100
    with pytest.raises(JudgeError, match="no verdict"):
        check(bad, good, calibration=_calibration(_llm()))
    with pytest.raises(JudgeError):
        check(good, bad)  # and it can never become a baseline


def test_llm_judge_needs_a_calibration(check):  # proves: 0001-AC9
    r = report(suite(20), judge=_llm())
    with pytest.raises(gate.GateError, match="no calibration"):
        check(r, r)
    assert check(r, r, calibration=_calibration(_llm())).outcome == gate.PASS


@pytest.mark.parametrize("change", [{"model": "m2"}, {"prompt": "Be kind. {input}{reference}{output}"}, {"pass_mark": 0.4}])
def test_calibration_must_match_the_judge(check, change):  # proves: 0001-AC9
    r = report(suite(20), judge=_llm())
    with pytest.raises(gate.GateError, match="different model, prompt or pass mark"):
        check(r, r, calibration=_calibration(_llm(**change)))


@pytest.mark.parametrize("false_passes, true_fails, trusted", [(0, 28, False), (0, 29, True), (1, 40, False), (0, 0, False)])
def test_false_pass_bound_decides_trust(false_passes, true_fails, trusted):  # proves: 0001-AC9
    calibration = _calibration(_llm(), false_passes, true_fails)
    assert (calibration.problems(identify(_llm())) == []) is trusted


def test_judge_of_unknown_kind_is_treated_as_a_model(check):  # proves: 0001-AC9
    class Mine:
        name, pass_mark = "mine", 0.5
        judge = ExactMatch().judge

    r = report(suite(20), judge=Mine())
    with pytest.raises(gate.GateError, match="deterministic = True"):
        check(r, r)


def test_baseline_from_another_judge_is_refused(check):
    now = report(suite(20), judge=NumericTolerance(0.5), reference="7")
    before = report(suite(20), judge=NumericTolerance(), reference="7")
    with pytest.raises(gate.GateError, match="different judge"):
        check(now, before)


# ---------- baselines from v0.1 ----------


def test_v01_baseline_still_loads(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"judge": "exact_match", "mean_score": 1.0, "scores": {k: 1.0 for k in suite(20)}}))
    result = gate.check(report(suite(20)), gate.load_baseline(path))
    assert result.outcome == gate.PASS
    assert "from v0.1" in result.notes[0]
    assert gate.check(report(suite(20) | {"c3": 0}), gate.load_baseline(path)).outcome == gate.FAIL


@pytest.mark.parametrize("content", ["{}", "[]", '{"judge": "exact_match", "scores": {}}', '{"kind": "run", "format": 2}'])
def test_unreadable_baseline_is_an_error(tmp_path, content):
    path = tmp_path / "baseline.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        gate.load_baseline(path)
