"""Unit tests for :mod:`src.ml.guardrails`."""

import pytest

from src.core.models import DecisionType
from src.ml.guardrails import (
    BudgetGuard,
    ConsistencyChecker,
    GuardrailConfig,
    GuardrailManager,
    GuardrailViolation,
    HallucinationDetector,
    LoopGuard,
)


class TestLoopGuard:
    def test_iteration_within_limit(self):
        guard = LoopGuard(max_iterations=3)

        assert guard.check_iteration_limit("task-1", 2) is True
        assert guard.violations == []

    def test_iteration_limit_exceeded_records_violation(self):
        guard = LoopGuard(max_iterations=3)

        assert guard.check_iteration_limit("task-1", 3) is False
        assert len(guard.violations) == 1
        violation = guard.violations[0]
        assert violation.violation_type is GuardrailViolation.LOOP_LIMIT_EXCEEDED
        assert violation.severity == "error"
        assert violation.metadata == {"task_id": "task-1", "iteration": 3}

    def test_new_states_are_accepted(self):
        guard = LoopGuard()

        assert guard.check_state_repetition("task-1", "state-a") is True
        assert guard.check_state_repetition("task-1", "state-b") is True
        assert guard.state_history["task-1"] == ["state-a", "state-b"]

    def test_repeated_state_is_rejected(self):
        guard = LoopGuard()
        guard.check_state_repetition("task-1", "state-a")

        assert guard.check_state_repetition("task-1", "state-a") is False
        assert len(guard.violations) == 1

    def test_states_are_tracked_per_task(self):
        guard = LoopGuard()
        guard.check_state_repetition("task-1", "state-a")

        assert guard.check_state_repetition("task-2", "state-a") is True

    def test_state_history_is_bounded(self):
        guard = LoopGuard()
        for i in range(60):
            guard.check_state_repetition("task-1", f"state-{i}")

        assert len(guard.state_history["task-1"]) == 50
        assert guard.state_history["task-1"][0] == "state-10"

    def test_reset_clears_task_state(self):
        guard = LoopGuard()
        guard.check_state_repetition("task-1", "state-a")

        guard.reset("task-1")

        assert "task-1" not in guard.state_history
        # Resetting an unknown task is a no-op
        guard.reset("unknown-task")

    def test_reset_clears_iteration_counts(self):
        guard = LoopGuard()
        guard.iteration_counts["task-1"] = 4

        guard.reset("task-1")

        assert guard.iteration_counts == {}


class TestBudgetGuard:
    def test_operation_within_budget(self):
        guard = BudgetGuard(max_cost_usd=1.0)

        assert guard.check_budget(0.1, "analysis") is True
        assert guard.violations == []

    def test_operation_exceeding_budget_is_blocked(self):
        guard = BudgetGuard(max_cost_usd=0.5)

        assert guard.check_budget(0.6, "analysis") is False
        violation = guard.violations[0]
        assert violation.violation_type is GuardrailViolation.COST_BUDGET_EXCEEDED
        assert violation.severity == "critical"

    def test_warning_when_approaching_budget(self):
        guard = BudgetGuard(max_cost_usd=1.0)

        assert guard.check_budget(0.85, "analysis") is True
        assert [v.severity for v in guard.violations] == ["warning"]

    def test_warning_is_only_raised_once(self):
        guard = BudgetGuard(max_cost_usd=1.0)
        guard.check_budget(0.85)
        guard.record_cost(0.85)

        guard.check_budget(0.1)

        assert len(guard.violations) == 1

    def test_record_cost_accumulates(self):
        guard = BudgetGuard(max_cost_usd=1.0)
        guard.record_cost(0.2, "toxicity")
        guard.record_cost(0.3, "policy")

        assert guard.current_cost_usd == pytest.approx(0.5)
        assert [c["operation"] for c in guard.operation_costs] == [
            "toxicity",
            "policy",
        ]

    def test_remaining_budget_is_never_negative(self):
        guard = BudgetGuard(max_cost_usd=0.5)
        guard.record_cost(0.75)

        assert guard.get_remaining_budget() == 0

    def test_budget_summary(self):
        guard = BudgetGuard(max_cost_usd=1.0)
        guard.record_cost(0.25, "toxicity")
        guard.check_budget(5.0, "expensive")

        summary = guard.get_budget_summary()

        assert summary["max_budget_usd"] == 1.0
        assert summary["current_cost_usd"] == 0.25
        assert summary["remaining_usd"] == 0.75
        assert summary["utilization_percent"] == 25.0
        assert summary["total_operations"] == 1
        assert summary["violations"] == 1


class TestHallucinationDetector:
    def test_sound_decision_has_no_issues(self, make_decision, content_state):
        detector = HallucinationDetector()

        result = detector.check_for_hallucination(make_decision(), content_state)

        assert result["hallucination_detected"] is False
        assert result["issues"] == []
        assert result["confidence_adjustment"] == 0
        assert detector.violations == []

    def test_contradiction_between_reasoning_and_content(
        self, make_decision, content_state
    ):
        detector = HallucinationDetector()
        content_state["content_text"] = "this is toxic garbage"
        decision = make_decision(reasoning="There is no toxicity in this content.")

        result = detector.check_for_hallucination(decision, content_state)

        assert result["hallucination_detected"] is True
        assert "Claims no toxicity but content contains toxic language" in result["issues"]
        assert detector.violations[0].agent_name == decision.agent_name

    def test_contradiction_between_reasoning_and_action(
        self, make_decision, content_state
    ):
        detector = HallucinationDetector()
        decision = make_decision(
            decision=DecisionType.REMOVE,
            reasoning="I found no violations at all in this content.",
        )

        result = detector.check_for_hallucination(decision, content_state)

        assert "Claims no violations but recommends removal/warning" in result["issues"]

    def test_unsupported_quoted_claim(self, make_decision, content_state):
        detector = HallucinationDetector()
        decision = make_decision(
            reasoning="The user said 'i will find you' which is threatening."
        )

        result = detector.check_for_hallucination(decision, content_state)

        assert any("i will find you" in issue for issue in result["issues"])

    def test_supported_quoted_claim_is_not_flagged(self, make_decision, content_state):
        detector = HallucinationDetector()
        content_state["content_text"] = "This is a perfectly ordinary message."
        decision = make_decision(
            reasoning="The user said 'perfectly ordinary' which is harmless."
        )

        result = detector.check_for_hallucination(decision, content_state)

        assert result["issues"] == []

    def test_high_confidence_with_minimal_reasoning(self, make_decision, content_state):
        detector = HallucinationDetector()
        decision = make_decision(confidence=0.95, reasoning="Fine.")

        result = detector.check_for_hallucination(decision, content_state)

        assert "Very high confidence with minimal reasoning" in result["issues"]

    def test_high_confidence_with_uncertain_language(
        self, make_decision, content_state
    ):
        detector = HallucinationDetector()
        decision = make_decision(
            confidence=0.85,
            reasoning=(
                "This content might be problematic, but it is unclear whether "
                "the community guidelines were actually violated here."
            ),
        )

        result = detector.check_for_hallucination(decision, content_state)

        assert "High confidence with uncertain language" in result["issues"]

    def test_low_confidence_with_definitive_language(
        self, make_decision, content_state
    ):
        detector = HallucinationDetector()
        decision = make_decision(
            confidence=0.3,
            reasoning=(
                "This content clearly violates the community guidelines and "
                "definitely warrants an enforcement action by a moderator."
            ),
        )

        result = detector.check_for_hallucination(decision, content_state)

        assert "Low confidence with definitive language" in result["issues"]

    def test_fabricated_numbers_require_more_than_two(
        self, make_decision, content_state
    ):
        detector = HallucinationDetector()
        few = make_decision(
            reasoning="Two signals were observed: 12 flags and 34 reports overall."
        )
        many = make_decision(
            reasoning="Observed 12 flags, 34 reports, 56 appeals and 78 strikes."
        )

        assert detector.check_for_hallucination(few, content_state)["issues"] == []
        assert any(
            "numbers not in source" in issue
            for issue in detector.check_for_hallucination(many, content_state)["issues"]
        )

    def test_confidence_adjustment_scales_with_issue_count(
        self, make_decision, content_state
    ):
        detector = HallucinationDetector()
        content_state["content_text"] = "this is toxic garbage"
        decision = make_decision(
            decision=DecisionType.REMOVE,
            confidence=0.99,
            reasoning="No toxicity, no violations.",
        )

        result = detector.check_for_hallucination(decision, content_state)

        assert result["issue_count"] == 3
        assert result["confidence_adjustment"] == pytest.approx(-0.3)


class TestConsistencyChecker:
    def test_single_decision_is_always_consistent(self, make_decision, content_state):
        checker = ConsistencyChecker()

        result = checker.check_decision_consistency([make_decision()], content_state)

        assert result == {"consistent": True, "issues": []}

    def test_agreeing_decisions_are_consistent(self, make_decision, content_state):
        checker = ConsistencyChecker()
        decisions = [make_decision(agent_name="A"), make_decision(agent_name="B")]

        result = checker.check_decision_consistency(decisions, content_state)

        assert result["consistent"] is True
        assert result["issue_count"] == 0

    def test_conflicting_approve_and_remove(self, make_decision, content_state):
        checker = ConsistencyChecker()
        decisions = [
            make_decision(agent_name="A", decision=DecisionType.APPROVE),
            make_decision(agent_name="B", decision=DecisionType.REMOVE),
        ]

        result = checker.check_decision_consistency(decisions, content_state)

        assert result["consistent"] is False
        assert "Conflicting decisions" in result["issues"][0]
        assert checker.violations[0].violation_type is (
            GuardrailViolation.INCONSISTENT_REASONING
        )

    def test_cascading_low_confidence(self, make_decision, content_state):
        checker = ConsistencyChecker()
        decisions = [make_decision(agent_name=str(i), confidence=0.4) for i in range(3)]

        result = checker.check_decision_consistency(decisions, content_state)

        assert any("Cascading low confidence" in issue for issue in result["issues"])

    def test_two_low_confidence_decisions_are_tolerated(
        self, make_decision, content_state
    ):
        checker = ConsistencyChecker()
        decisions = [make_decision(agent_name=str(i), confidence=0.4) for i in range(2)]

        result = checker.check_decision_consistency(decisions, content_state)

        assert result["consistent"] is True

    def test_inconsistent_toxicity_assessment(self, make_decision, content_state):
        checker = ConsistencyChecker()
        decisions = [
            make_decision(agent_name="A", reasoning="There is no toxicity here."),
            make_decision(agent_name="B", reasoning="This shows high toxicity."),
        ]

        result = checker.check_decision_consistency(decisions, content_state)

        assert "Inconsistent toxicity assessment across agents" in result["issues"]


class TestGuardrailManager:
    def test_defaults_are_used_without_config(self):
        manager = GuardrailManager()

        assert manager.config.max_reasoning_iterations == 10
        assert manager.loop_guard.max_iterations == 10
        assert manager.budget_guard.max_cost_usd == pytest.approx(1.0)

    def test_all_guardrails_pass_for_healthy_state(self, content_state):
        manager = GuardrailManager()

        result = manager.check_all_guardrails(content_state, current_iteration=1)

        assert result["passed"] is True
        assert result["violations"] == []
        assert result["warnings"] == []
        assert result["violation_details"] == []

    def test_loop_limit_failure(self, content_state):
        manager = GuardrailManager(GuardrailConfig(max_reasoning_iterations=2))

        result = manager.check_all_guardrails(content_state, current_iteration=2)

        assert result["passed"] is False
        assert "Loop limit exceeded" in result["violations"]

    def test_budget_failure(self, content_state):
        manager = GuardrailManager(GuardrailConfig(max_cost_usd=0.01))

        result = manager.check_all_guardrails(content_state, operation_cost=0.5)

        assert result["passed"] is False
        assert "Cost budget exceeded" in result["violations"]

    def test_hallucination_warning_for_latest_decision(
        self, make_decision, content_state
    ):
        manager = GuardrailManager()
        content_state["content_text"] = "this is toxic garbage"
        content_state["agent_decisions"] = [
            make_decision(agent_name="Toxicity Detection Agent", reasoning="No toxicity found.")
        ]

        result = manager.check_all_guardrails(content_state)

        assert result["passed"] is True
        assert result["warnings"] == [
            "Potential hallucination in Toxicity Detection Agent"
        ]

    def test_hallucination_check_can_be_disabled(self, make_decision, content_state):
        manager = GuardrailManager(GuardrailConfig(hallucination_check_enabled=False))
        content_state["content_text"] = "this is toxic garbage"
        content_state["agent_decisions"] = [make_decision(reasoning="No toxicity found.")]

        result = manager.check_all_guardrails(content_state)

        assert result["warnings"] == []

    def test_consistency_warning_for_multiple_decisions(
        self, make_decision, content_state
    ):
        manager = GuardrailManager()
        content_state["agent_decisions"] = [
            make_decision(agent_name="A", decision=DecisionType.APPROVE),
            make_decision(agent_name="B", decision=DecisionType.REMOVE),
        ]

        result = manager.check_all_guardrails(content_state)

        assert "Inconsistent decisions detected" in result["warnings"]

    def test_summary_aggregates_violations(self, content_state):
        manager = GuardrailManager(
            GuardrailConfig(max_reasoning_iterations=1, max_cost_usd=0.01)
        )
        manager.check_all_guardrails(content_state, current_iteration=5, operation_cost=1.0)

        summary = manager.get_summary()

        assert summary["total_violations"] == 2
        assert summary["violations_by_type"] == {
            "loop_limit_exceeded": 1,
            "cost_budget_exceeded": 1,
        }
        assert summary["violations_by_severity"]["error"] == 1
        assert summary["violations_by_severity"]["critical"] == 1
        assert summary["budget_summary"]["max_budget_usd"] == 0.01
