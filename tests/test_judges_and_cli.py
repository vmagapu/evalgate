"""Judges, replay and the command line. Each command runs the way a user would run it."""

import json
import subprocess
import sys

import pytest

from evalgate import ab, cli
from evalgate.calibration import LabeledExample, calibrate, load_calibration
from evalgate.cases import EvalCase, load_cases
from evalgate.judges import ExactMatch, JudgeError, LLMJudge, MustContain, identify
from evalgate.runner import load_report, replay, run_suite

FACTS = EvalCase("facts", "q", ["alpha", "beta"])


# ---------- AC7 ----------


def test_must_contain_needs_every_fact():  # proves: 0001-AC7
    half = run_suite(lambda c: "only alpha", [FACTS], MustContain())
    assert half.mean_score == 0.5 and half.pass_rate == 0.0
    assert run_suite(lambda c: "alpha beta", [FACTS], MustContain()).pass_rate == 1.0


def test_each_judge_has_its_own_pass_mark():  # proves: 0001-AC7
    assert run_suite(lambda c: "only alpha", [FACTS], MustContain(pass_mark=0.5)).pass_rate == 1.0
    judge = LLMJudge(lambda p: '{"score": 0.7}', model="m", pass_mark=0.8)
    assert run_suite(lambda c: "x", [FACTS], judge).pass_rate == 0.0


@pytest.mark.parametrize("mark", [0, -1, 1.1, float("nan")])
def test_a_pass_mark_that_means_nothing_is_refused(mark):  # proves: 0001-AC7
    with pytest.raises(ValueError):
        identify(MustContain(pass_mark=mark))


# ---------- AC8 ----------


@pytest.mark.parametrize("answer", ["looks fine", '{"score": 7}', '{"score": NaN}', '{"reasoning": "ok"}', ""])
def test_nonsense_from_the_judge_is_not_a_score(answer):  # proves: 0001-AC8
    with pytest.raises(JudgeError):
        LLMJudge(lambda p: answer, model="m").judge(FACTS, "x")


def test_judge_outage_is_not_an_agent_failure():  # proves: 0001-AC8
    def outage(prompt):
        raise ConnectionError("503")

    report = run_suite(lambda c: "alpha beta", [FACTS], LLMJudge(outage, model="m"), runs=2)
    assert report.errors == 0 and len(report.judge_errors) == 2
    assert report.results[0].output == "alpha beta"  # kept, so it can be replayed
    with pytest.raises(JudgeError):
        report.pass_rate


def test_missing_reference_is_not_an_agent_failure():  # proves: 0001-AC8
    report = run_suite(lambda c: "None", [EvalCase("x", "q")], ExactMatch())
    assert report.judge_errors


def test_agent_that_returns_no_text_is_an_agent_failure():  # proves: 0001-AC8
    report = run_suite(lambda c: None, [FACTS], ExactMatch())
    assert report.errors == 5 and not report.judge_errors


@pytest.mark.parametrize("verdict", ["A", "First", None, ""])
def test_nonsense_comparison_is_not_a_tie(verdict):  # proves: 0001-AC8
    with pytest.raises(JudgeError):
        ab.compare(lambda c: "a", lambda c: "b", [FACTS], lambda *a: verdict)


def test_labels_must_be_booleans():
    with pytest.raises(ValueError, match="true or false"):
        LabeledExample.from_dict({"case": {"id": "a", "input": "q"}, "output": "x", "human_pass": "false"})


# ---------- AC11 ----------


def test_replay_never_calls_the_agent_and_uses_the_new_judge():  # proves: 0001-AC11
    calls = []

    def agent(case):
        calls.append(case.id)
        return "only alpha"

    saved = run_suite(agent, [FACTS], MustContain(), runs=3)
    again = replay(saved, [FACTS], MustContain(pass_mark=0.5))
    assert len(calls) == 3
    assert saved.pass_rate == 0.0 and again.pass_rate == 1.0
    assert [r.output for r in again.results] == [r.output for r in saved.results]


def test_replay_refuses_a_changed_input():  # proves: 0001-AC11
    saved = run_suite(lambda c: "alpha beta", [FACTS], MustContain())
    with pytest.raises(ValueError, match="input changed .*facts"):
        replay(saved, [EvalCase("facts", "another question", FACTS.reference)], MustContain())
    with pytest.raises(ValueError, match="no saved output for: new"):
        replay(saved, [FACTS, EvalCase("new", "q", "x")], MustContain())


def test_replay_keeps_agent_failures():  # proves: 0001-AC11
    def crash(case):
        raise RuntimeError("boom")

    again = replay(run_suite(crash, [FACTS], MustContain()), [FACTS], MustContain())
    assert again.pass_rate == 0.0 and again.errors == 5


# ---------- AC10 ----------

AGENTS = '''
import json
def good(case): return case.reference
def worse(case): return "wrong" if int(case.id) % 2 else case.reference
def shaky(case, seen={}):
    seen[case.id] = seen.get(case.id, 0) + 1
    return "wrong" if case.id in "01" and seen[case.id] <= 2 else case.reference
class Judge:
    name, pass_mark = "house", 0.5
    def judge(self, case, output):
        from evalgate.judges import Judgment
        return Judgment(float(output == case.reference))
class Broken(Judge):
    def judge(self, case, output): raise ConnectionError("503")
'''


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "agents", raising=False)
    (tmp_path / "agents.py").write_text(AGENTS)
    (tmp_path / "cases.jsonl").write_text(
        "".join(json.dumps({"id": str(i), "input": f"q{i}", "reference": f"a{i}"}) + "\n" for i in range(20))
    )
    return tmp_path


def run(agent, *more, judge="exact"):
    return cli.main(["run", "--agent", f"agents:{agent}", "--cases", "cases.jsonl", "--judge", judge, *more])


def test_commands_and_exit_codes(folder, capsys):  # proves: 0001-AC10
    assert run("good") == 0
    assert cli.main(["record", "run.json"]) == 0
    assert cli.main(["check", "run.json"]) == 0
    assert run("worse", "--out", "worse.json") == 0  # running is not judging
    assert cli.main(["check", "worse.json"]) == 1
    assert run("shaky", "--out", "shaky.json") == 0
    assert cli.main(["check", "shaky.json"]) == 3
    assert "GATE CANNOT TELL" in capsys.readouterr().out
    assert cli.main(["check", "shaky.json", "--allow-cannot-tell"]) == 0
    assert cli.main(["check", "worse.json", "--allow-cannot-tell"]) == 1  # the flag never hides a failure
    assert cli.main(["replay", "run.json", "--cases", "cases.jsonl", "--judge", "exact"]) == 0
    assert cli.main(["check", "replay.json"]) == 0


def test_whatever_cannot_be_measured_exits_2(folder):  # proves: 0001-AC10
    assert run("missing") == 2
    assert run("good", "--runs", "0") == 2
    assert run("good", judge="agents:Broken") == 2
    assert load_report("run.json").results[0].output == "a0"  # the answers were kept
    assert cli.main(["record", "run.json"]) == 2 and not (folder / "baseline.json").exists()
    assert cli.main(["check", "nowhere.json"]) == 2
    assert run("good", judge="agents:Judge") == 0
    assert cli.main(["record", "run.json"]) == 0
    assert cli.main(["check", "run.json"]) == 2  # no calibration


def test_calibrate_command_unlocks_the_gate(folder):  # proves: 0001-AC10
    def labels(fails):
        rows = [("a1", True)] * 5 + [("wrong", False)] * fails
        case = {"id": "1", "input": "q1", "reference": "a1"}
        text = "".join(json.dumps({"case": case, "output": o, "human_pass": h}) + "\n" for o, h in rows)
        (folder / "labels.jsonl").write_text(text)

    command = ["calibrate", "--judge", "agents:Judge", "--labels", "labels.jsonl"]
    labels(10)
    assert cli.main(command) == 1
    labels(29)
    assert cli.main(command) == 0
    assert run("good", judge="agents:Judge") == 0
    assert cli.main(["record", "run.json"]) == 0
    assert cli.main(["check", "run.json", "--calibration", "calibration.json"]) == 0


def test_installed_command_finds_modules_in_the_current_folder(folder):  # proves: 0001-AC10
    command = [sys.executable, "-m", "evalgate", "run", "--agent", "agents:good", "--cases", "cases.jsonl", "--judge", "exact"]
    done = subprocess.run(command, capture_output=True, text=True, cwd=folder)
    assert done.returncode == 0, done.stderr
    assert "cases=20  answers=100" in done.stdout


def test_saved_files_survive_a_round_trip(folder):
    report = run_suite(lambda c: "é", load_cases("cases.jsonl"), ExactMatch(), runs=2)
    report.save("r.json")
    assert load_report("r.json") == report
    calibration = calibrate(ExactMatch(), [LabeledExample(FACTS, "x", False)])
    calibration.save("c.json")
    assert load_calibration("c.json") == calibration
