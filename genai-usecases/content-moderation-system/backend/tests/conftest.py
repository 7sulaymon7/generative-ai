"""Shared pytest configuration and fixtures for the backend unit tests.

``src/__init__.py`` eagerly imports the full application stack (chromadb,
langgraph, transformers, the FastAPI layer, ...). Unit tests only need
individual leaf modules, so a lightweight placeholder is registered for the
``src`` package to make its submodules importable without that side effect.
"""

import sys
import types
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

if "src" not in sys.modules:
    _src_package = types.ModuleType("src")
    _src_package.__path__ = [str(BACKEND_DIR / "src")]
    sys.modules["src"] = _src_package

from src.core.models import AgentDecision, DecisionType, UserProfile  # noqa: E402


@pytest.fixture
def make_decision():
    """Factory for ``AgentDecision`` objects with sensible defaults."""

    def _make(
        agent_name="Toxicity Detection Agent",
        decision=DecisionType.APPROVE,
        confidence=0.8,
        reasoning="The content does not violate any community policy.",
        flags=None,
        recommendations=None,
        extracted_data=None,
        requires_human_review=False,
    ):
        return AgentDecision(
            agent_name=agent_name,
            decision=decision,
            confidence=confidence,
            reasoning=reasoning,
            flags=list(flags or []),
            recommendations=list(recommendations or []),
            extracted_data=dict(extracted_data or {}),
            requires_human_review=requires_human_review,
        )

    return _make


@pytest.fixture
def make_user_profile():
    """Factory for ``UserProfile`` objects with sensible defaults."""

    def _make(
        user_id="USR-1",
        username="tester",
        account_age_days=400,
        total_posts=120,
        total_violations=0,
        previous_warnings=0,
        previous_suspensions=0,
        reputation_score=0.8,
        reputation_tier="trusted",
        **kwargs,
    ):
        return UserProfile(
            user_id=user_id,
            username=username,
            account_age_days=account_age_days,
            total_posts=total_posts,
            total_violations=total_violations,
            previous_warnings=previous_warnings,
            previous_suspensions=previous_suspensions,
            reputation_score=reputation_score,
            reputation_tier=reputation_tier,
            **kwargs,
        )

    return _make


@pytest.fixture
def content_state():
    """Minimal ``ContentState`` mapping used as agent context."""
    return {
        "content_id": "CNT-1",
        "content_text": "This is a perfectly ordinary message.",
        "agent_decisions": [],
    }
