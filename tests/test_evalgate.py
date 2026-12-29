"""Tests: deterministic throughout — no network, no model, fully reproducible."""

import pytest

from evalgate import ab, calibration
from evalgate.cases import EvalCase, load_cases
from evalgate.judges import ExactMatch, Judgment, LLMJudge, MustContain, NumericTolerance
from evalgate.runner import run_suite

C1 = EvalCase("c1", "2+2?", reference="4", tags=("math",))
C2 = EvalCase("c2", "capital of France?", reference="Paris", tags=("geo",))
C3 = EvalCase("c3", "3*3?", reference="9", tags=("math",))


# ---------- cases ----------

def test_load_cases_rejects_duplicates(tmp_path):
    p = tmp_path / "cases.jsonl"
    p.write_text('{"id":"a","input":"x"}\n{"id":"a","input":"y"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(p)


def test_load_cases_skips_comments_and_blanks(tmp_path):
    p = tmp_path / "cases.jsonl"
    p.write_text('# header\n\n{"id":"a","input":"x","tags":["t"]}\n')
    cases = load_cases(p)
    assert len(cases) == 1 and cases[0].tags == ("t",)


# ---------- judges ----------

def test_judgment_rejects_out_of_range_score():
    with pytest.raises(ValueError):
        Judgment(1.5)


def test_must_contain_partial_credit():
    case = EvalCase("x", "q", reference=["alpha", "beta", "gamma"])
    j = MustContain().judge(case, "alpha and GAMMA appear")
    assert j.score == pytest.approx(2 / 3)
    assert "beta" in j.reasoning


def test_numeric_tolerance_parses_last_number():
    case = EvalCase("x", "q", reference=1798.65)
    assert NumericTolerance().judge(case, "Payment: $1,798.65").score == 1.0
    assert NumericTolerance().judge(case, "Payment: $1,802.00").score == 0.0
    assert NumericTolerance().judge(case, "no numbers here").score == 0.0


def test_llm_judge_parses_json():
    judge = LLMJudge(lambda p: 'noise {"score": 0.8, "reasoning": "ok"} noise', model="m")
    assert judge.judge(C1, "4").score == 0.8


# ---------- runner ----------

def _good_agent(case):
    return {"c1": "4", "c2": "Paris", "c3": "9"}[case.id]


def test_run_suite_aggregates_and_tags():
    report = run_suite(_good_agent, [C1, C2, C3], ExactMatch())
    assert report.mean_score == 1.0
    assert report.by_tag() == {"geo": 1.0, "math": 1.0}


def test_run_suite_records_agent_crash_as_failure():
    def crashy(case):
        raise RuntimeError("boom")

    report = run_suite(crashy, [C1], ExactMatch())
    assert report.mean_score == 0.0
    assert report.errors == 5  # one per run
    assert report.results[0].error is not None


# ---------- calibration ----------

class _AlwaysPass:
    name = "always_pass"
    pass_mark = 0.5

    def judge(self, case, output):
        return Judgment(1.0)


def test_calibration_detects_sycophantic_judge():
    labeled = [
        calibration.LabeledExample(C1, "4", human_pass=True),
        calibration.LabeledExample(C1, "5", human_pass=False),
        calibration.LabeledExample(C2, "Paris", human_pass=True),
        calibration.LabeledExample(C2, "Lyon", human_pass=False),
    ]
    cal = calibration.calibrate(_AlwaysPass(), labeled)
    assert cal.agreement == 0.5
    assert cal.cohens_kappa == 0.0  # no better than chance
    assert cal.false_pass_rate == 1.0  # passes everything humans failed


def test_calibration_perfect_judge():
    labeled = [
        calibration.LabeledExample(C1, "4", human_pass=True),
        calibration.LabeledExample(C1, "5", human_pass=False),
    ]
    cal = calibration.calibrate(ExactMatch(), labeled)
    assert cal.agreement == 1.0
    assert cal.cohens_kappa == 1.0
    assert cal.disagreements == ()


# ---------- A/B ----------

def test_ab_unblinds_verdicts_correctly():
    cases = [EvalCase(f"c{i}", "q", reference="good") for i in range(40)]
    agent_a = lambda c: "bad answer"  # noqa: E731
    agent_b = lambda c: "good answer"  # noqa: E731

    def prefers_good(case, first, second):
        return "first" if "good" in first else "second"

    result = ab.compare(agent_a, agent_b, cases, prefers_good, seed=7)
    # B must win every case regardless of randomized presentation order.
    assert result.wins_b == 40 and result.wins_a == 0
    assert result.p_value < 1e-9
    assert 0 < len(result.flipped_case_ids) < 40  # order really was randomized


def test_ab_ties_and_null_result():
    cases = [EvalCase(f"c{i}", "q") for i in range(10)]
    same = lambda c: "identical"  # noqa: E731
    result = ab.compare(same, same, cases, lambda c, f, s: "tie")
    assert result.ties == 10 and result.p_value == 1.0


def test_sign_test_known_value():
    # 9 wins / 1 loss: two-sided p = 2 * (C(10,9)+C(10,10)) / 2^10 = 22/1024
    assert ab._sign_test_p(9, 1) == pytest.approx(22 / 1024)
