"""Unit tests for :mod:`src.utils.evaluation`."""

import json

import pytest

from src.utils.evaluation import (
    ABTestingFramework,
    CostMetrics,
    CostTracker,
    LatencyTracker,
    LLMJudge,
)

INPUT_COST = CostMetrics.INPUT_TOKEN_COST
OUTPUT_COST = CostMetrics.OUTPUT_TOKEN_COST


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    """Minimal stand-in for ``ChatGoogleGenerativeAI``."""

    def __init__(self, content=""):
        self.content = content
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return FakeResponse(self.content)


@pytest.fixture
def judge_payload():
    return {
        "overall_score": 8.5,
        "accuracy_score": 9.0,
        "reasoning_score": 8.0,
        "consistency_score": 7.5,
        "fairness_score": 9.5,
        "strengths": ["clear reasoning"],
        "weaknesses": ["ignored user history"],
        "improvements": ["consider reputation"],
        "confidence": 0.88,
        "judge_reasoning": "The decision matches the policy.",
    }


class TestCostTracker:
    def test_single_call_cost(self):
        tracker = CostTracker()

        record = tracker.track_llm_call("Toxicity Agent", 1000, 500)

        expected = 1000 * INPUT_COST + 500 * OUTPUT_COST
        assert record["cost_usd"] == pytest.approx(expected)
        assert record["agent"] == "Toxicity Agent"
        assert record["model"] == "gemini-flash"
        assert "budget_exceeded" not in record

    def test_metrics_accumulate_across_calls(self):
        tracker = CostTracker()
        tracker.track_llm_call("A", 100, 50)
        tracker.track_llm_call("A", 200, 100)
        tracker.track_llm_call("B", 300, 150)

        assert tracker.metrics.api_calls == 3
        assert tracker.metrics.total_input_tokens == 600
        assert tracker.metrics.total_output_tokens == 300
        assert set(tracker.metrics.agent_costs) == {"A", "B"}
        assert tracker.metrics.agent_costs["A"] == pytest.approx(
            300 * INPUT_COST + 150 * OUTPUT_COST
        )

    def test_budget_exceeded_is_flagged(self):
        tracker = CostTracker(budget_limit_usd=1e-6)

        record = tracker.track_llm_call("A", 1000, 1000)

        assert record["budget_exceeded"] is True

    def test_summary_without_budget(self):
        tracker = CostTracker()
        tracker.track_llm_call("A", 1_000_000, 1_000_000)

        summary = tracker.get_summary()

        assert summary["total_cost_usd"] == pytest.approx(0.375)
        assert summary["total_tokens"] == 2_000_000
        assert summary["api_calls"] == 1
        assert summary["avg_cost_per_call"] == pytest.approx(0.375)
        assert summary["agent_costs"] == {"A": pytest.approx(0.375)}
        assert summary["budget_limit"] is None
        assert summary["budget_remaining"] is None
        assert summary["budget_exceeded"] is False

    def test_summary_with_budget(self):
        tracker = CostTracker(budget_limit_usd=1.0)
        tracker.track_llm_call("A", 1_000_000, 1_000_000)

        summary = tracker.get_summary()

        assert summary["budget_limit"] == 1.0
        assert summary["budget_remaining"] == pytest.approx(0.625)
        assert summary["budget_exceeded"] is False

    def test_summary_avoids_division_by_zero(self):
        summary = CostTracker().get_summary()

        assert summary["api_calls"] == 0
        assert summary["avg_cost_per_call"] == 0

    def test_reset_clears_metrics_and_history(self):
        tracker = CostTracker()
        tracker.track_llm_call("A", 100, 100)

        tracker.reset()

        assert tracker.session_costs == []
        assert tracker.metrics.api_calls == 0
        assert tracker.metrics.total_cost_usd == 0.0


class TestLatencyTracker:
    @pytest.fixture
    def clock(self, monkeypatch):
        """Deterministic monotonic clock advancing 0.5s per call."""
        ticks = iter([1.0, 1.5, 2.0, 3.5, 4.0, 4.25])

        monkeypatch.setattr("src.utils.evaluation.time.time", lambda: next(ticks))
        return ticks

    def test_start_and_end_timer(self, clock):
        tracker = LatencyTracker()

        start = tracker.start_timer("Agent A")
        metric = tracker.end_timer("Agent A", metadata={"content_id": "CNT-1"})

        assert start == 1.0
        assert metric.agent_name == "Agent A"
        assert metric.duration_ms == pytest.approx(500.0)
        assert metric.metadata == {"content_id": "CNT-1"}
        assert tracker.active_timers == {}
        assert tracker.measurements == [metric]

    def test_end_timer_without_start_has_zero_duration(self, clock):
        tracker = LatencyTracker()

        metric = tracker.end_timer("Agent A")

        assert metric.duration_ms == 0.0
        assert metric.start_time == metric.end_time

    def test_empty_summary(self):
        assert LatencyTracker().get_summary() == {
            "total_measurements": 0,
            "total_time_ms": 0,
            "avg_time_ms": 0,
            "agent_latencies": {},
        }

    def test_summary_groups_measurements_per_agent(self, clock):
        tracker = LatencyTracker()
        tracker.start_timer("Agent A")  # 1.0
        tracker.end_timer("Agent A")  # 1.5 -> 500ms
        tracker.start_timer("Agent A")  # 2.0
        tracker.end_timer("Agent A")  # 3.5 -> 1500ms
        tracker.start_timer("Agent B")  # 4.0
        tracker.end_timer("Agent B")  # 4.25 -> 250ms

        summary = tracker.get_summary()

        assert summary["total_measurements"] == 3
        assert summary["total_time_ms"] == pytest.approx(2250.0)
        assert summary["avg_time_ms"] == pytest.approx(750.0)
        assert summary["agent_latencies"]["Agent A"] == {
            "calls": 2,
            "total_ms": 2000.0,
            "avg_ms": 1000.0,
            "min_ms": 500.0,
            "max_ms": 1500.0,
        }
        assert summary["agent_latencies"]["Agent B"]["calls"] == 1

    def test_reset(self, clock):
        tracker = LatencyTracker()
        tracker.start_timer("Agent A")
        tracker.end_timer("Agent A")

        tracker.reset()

        assert tracker.measurements == []
        assert tracker.active_timers == {}


class TestLLMJudge:
    def test_evaluation_is_parsed_from_response(
        self, make_decision, content_state, judge_payload
    ):
        llm = FakeLLM(f"Here is my evaluation:\n{json.dumps(judge_payload)}\nDone.")
        judge = LLMJudge(llm)

        evaluation = judge.evaluate_decision(make_decision(), content_state)

        assert evaluation.overall_score == 8.5
        assert evaluation.accuracy_score == 9.0
        assert evaluation.strengths == ["clear reasoning"]
        assert evaluation.confidence == 0.88
        assert evaluation.decision_id.startswith("Toxicity Detection Agent_")

    def test_prompt_contains_decision_and_content(
        self, make_decision, content_state, judge_payload
    ):
        llm = FakeLLM(json.dumps(judge_payload))
        judge = LLMJudge(llm)
        content_state["user_profile"] = {"reputation_score": 0.42}

        judge.evaluate_decision(
            make_decision(flags=["repeat_offender"]),
            content_state,
            ground_truth="approve",
        )

        prompt = llm.prompts[0]
        assert content_state["content_text"] in prompt
        assert "Toxicity Detection Agent" in prompt
        assert "repeat_offender" in prompt
        assert "GROUND TRUTH: approve" in prompt
        assert "0.42" in prompt

    def test_previous_decisions_are_included_in_prompt(
        self, make_decision, content_state, judge_payload
    ):
        llm = FakeLLM(json.dumps(judge_payload))
        judge = LLMJudge(llm)
        previous = [make_decision(agent_name=f"Agent {i}") for i in range(4)]

        judge.evaluate_decision(make_decision(), content_state, previous_decisions=previous)

        prompt = llm.prompts[0]
        assert "PREVIOUS DECISIONS FOR CONSISTENCY CHECK:" in prompt
        # Only the three most recent decisions are included
        assert "Agent 0" not in prompt
        assert "Agent 3" in prompt

    def test_malformed_response_falls_back_to_neutral_evaluation(
        self, make_decision, content_state
    ):
        judge = LLMJudge(FakeLLM("I cannot evaluate this."))

        evaluation = judge.evaluate_decision(make_decision(), content_state)

        assert evaluation.overall_score == 7.0
        assert evaluation.confidence == 0.5
        assert evaluation.judge_reasoning == "Automated fallback evaluation"
        assert evaluation.weaknesses[0].startswith("Evaluation error:")

    def test_missing_fields_use_defaults(self, make_decision, content_state):
        judge = LLMJudge(FakeLLM(json.dumps({"overall_score": 6.0})))

        evaluation = judge.evaluate_decision(make_decision(), content_state)

        assert evaluation.overall_score == 6.0
        assert evaluation.accuracy_score == 5.0
        assert evaluation.strengths == []
        assert evaluation.confidence == 0.7

    def test_cost_tracker_records_the_judge_call(
        self, make_decision, content_state, judge_payload
    ):
        tracker = CostTracker()
        judge = LLMJudge(FakeLLM(json.dumps(judge_payload)), cost_tracker=tracker)

        judge.evaluate_decision(make_decision(), content_state)

        assert tracker.metrics.api_calls == 1
        assert tracker.metrics.total_output_tokens == 300
        assert "LLM_Judge" in tracker.metrics.agent_costs

    def test_batch_evaluate_uses_matching_ground_truths(
        self, make_decision, content_state, judge_payload
    ):
        llm = FakeLLM(json.dumps(judge_payload))
        judge = LLMJudge(llm)
        pairs = [(make_decision(), content_state), (make_decision(), content_state)]

        evaluations = judge.batch_evaluate(pairs, ground_truths=["approve"])

        assert len(evaluations) == 2
        assert "GROUND TRUTH: approve" in llm.prompts[0]
        assert "GROUND TRUTH" not in llm.prompts[1]


class TestABTestingFramework:
    @pytest.fixture
    def framework(self, tmp_path):
        return ABTestingFramework(db_path=str(tmp_path / "ab_testing.db"))

    def test_tables_are_created(self, framework):
        with framework.get_connection() as conn:
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }

        assert {"ab_experiments", "ab_results"} <= tables

    def test_create_experiment_persists_configs(self, framework):
        experiment_id = framework.create_experiment(
            "threshold test",
            "compare toxicity thresholds",
            {"threshold": 0.5},
            {"threshold": 0.7},
        )

        with framework.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM ab_experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()

        assert experiment_id.startswith("exp_")
        assert row["name"] == "threshold test"
        assert row["status"] == "active"
        assert json.loads(row["variant_b_config"]) == {"threshold": 0.7}

    def test_results_are_aggregated_per_variant(self, framework):
        experiment_id = framework.create_experiment("t", "d", {}, {})
        framework.record_result(experiment_id, "CNT-1", "A", "approve", 0.9, 100.0, 0.01, 8.0)
        framework.record_result(experiment_id, "CNT-2", "A", "remove", 0.7, 300.0, 0.03, 6.0)
        framework.record_result(experiment_id, "CNT-3", "B", "approve", 0.5, 200.0, 0.02, 4.0)

        results = framework.get_experiment_results(experiment_id)

        variant_a = results["variants"]["A"]
        assert results["experiment_id"] == experiment_id
        assert variant_a["total_decisions"] == 2
        assert variant_a["avg_confidence"] == 0.8
        assert variant_a["avg_latency_ms"] == 200.0
        assert variant_a["total_cost_usd"] == 0.04
        assert variant_a["avg_judge_score"] == 7.0
        assert variant_a["appeal_rate"] == 0.0
        assert results["variants"]["B"]["total_decisions"] == 1

    def test_winner_is_the_higher_scoring_variant(self, framework):
        experiment_id = framework.create_experiment("t", "d", {}, {})
        framework.record_result(experiment_id, "CNT-1", "A", "approve", 0.9, 100.0, 0.01, 9.0)
        framework.record_result(experiment_id, "CNT-2", "B", "approve", 0.6, 100.0, 0.01, 4.0)

        recommendation = framework.get_experiment_results(experiment_id)["recommendation"]

        assert recommendation["winner"] == "A"
        assert recommendation["a_score"] > recommendation["b_score"]
        assert recommendation["confidence"] > 0
        assert "Variant A" in recommendation["reason"]

    def test_recommendation_requires_both_variants(self, framework):
        experiment_id = framework.create_experiment("t", "d", {}, {})
        framework.record_result(experiment_id, "CNT-1", "A", "approve", 0.9)

        results = framework.get_experiment_results(experiment_id)

        assert results["recommendation"] == {
            "winner": None,
            "reason": "Insufficient data",
        }

    def test_results_for_unknown_experiment_are_empty(self, framework):
        results = framework.get_experiment_results("exp_missing")

        assert results["variants"] == {}
        assert results["recommendation"]["winner"] is None

    def test_connection_rolls_back_on_error(self, framework):
        with pytest.raises(ValueError):
            with framework.get_connection() as conn:
                conn.execute(
                    "INSERT INTO ab_experiments (experiment_id, name) VALUES (?, ?)",
                    ("exp_rollback", "n"),
                )
                raise ValueError("boom")

        with framework.get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM ab_experiments WHERE experiment_id = ?",
                ("exp_rollback",),
            ).fetchone()

        assert row["c"] == 0
