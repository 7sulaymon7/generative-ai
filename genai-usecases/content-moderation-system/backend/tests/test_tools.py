"""Unit tests for :mod:`src.utils.tools`."""

import re

import pytest

from src.utils import tools


class FakeClassifier:
    """Stand-in for the ML classifier used by the detection helpers."""

    def __init__(self, toxicity=None, hate_speech=None, raises=False):
        self._toxicity = toxicity or {}
        self._hate_speech = hate_speech or {}
        self._raises = raises

    def predict_toxicity(self, text):
        if self._raises:
            raise RuntimeError("model unavailable")
        return dict(self._toxicity)

    def predict_hate_speech(self, text):
        if self._raises:
            raise RuntimeError("model unavailable")
        return dict(self._hate_speech)


@pytest.fixture
def use_classifier(monkeypatch):
    """Install a fake ML classifier into the tools module."""

    def _use(classifier):
        monkeypatch.setattr(tools, "get_ml_classifier", lambda: classifier)

    return _use


class TestAnalyzeTextSentiment:
    def test_positive_text(self):
        result = tools.analyze_text_sentiment("I love this, it is great")

        assert result["sentiment"] == "positive"
        assert result["score"] == pytest.approx(0.7)

    def test_negative_text(self):
        result = tools.analyze_text_sentiment("I hate this awful thing")

        assert result["sentiment"] == "negative"
        assert result["score"] == pytest.approx(-0.7)

    def test_neutral_when_no_sentiment_words(self):
        assert tools.analyze_text_sentiment("the meeting is at noon") == {
            "sentiment": "neutral",
            "score": 0.0,
        }

    def test_neutral_when_balanced(self):
        result = tools.analyze_text_sentiment("good and bad")

        assert result["sentiment"] == "neutral"
        assert result["score"] == 0.0

    def test_positive_score_is_capped(self):
        text = "love great awesome excellent good happy wonderful amazing"

        assert tools.analyze_text_sentiment(text)["score"] == 1.0

    def test_negative_score_is_floored(self):
        text = "hate bad terrible awful horrible disgusting worst pathetic"

        assert tools.analyze_text_sentiment(text)["score"] == -1.0


class TestDetectToxicity:
    def test_keyword_fallback_when_ml_disabled(self):
        result = tools.detect_toxicity("you are an idiot", use_ml=False)

        assert result["detection_method"] == "keyword"
        assert result["insult_count"] == 1

    def test_ml_result_is_enriched_with_keyword_counts(self, use_classifier):
        use_classifier(
            FakeClassifier(
                toxicity={
                    "toxicity_score": 0.91,
                    "toxicity_level": "severe",
                    "detection_method": "ml",
                }
            )
        )

        result = tools.detect_toxicity("you are an idiot")

        assert result["detection_method"] == "ml"
        assert result["toxicity_score"] == 0.91
        assert result["insult_count"] == 1
        assert result["profanity_count"] == 0
        assert result["threat_count"] == 0

    def test_falls_back_to_keywords_when_ml_raises(self, use_classifier):
        use_classifier(FakeClassifier(raises=True))

        result = tools.detect_toxicity("you are an idiot")

        assert result["detection_method"] == "keyword"

    def test_falls_back_to_keywords_when_no_classifier(self, use_classifier):
        use_classifier(None)

        result = tools.detect_toxicity("you are an idiot")

        assert result["detection_method"] == "keyword"


class TestDetectHateSpeechPatterns:
    def test_keyword_fallback_when_ml_disabled(self):
        result = tools.detect_hate_speech_patterns("nazi supremacist", use_ml=False)

        assert result["detection_method"] == "keyword"
        assert result["score"] == pytest.approx(0.6)

    def test_ml_result_is_mapped_to_common_shape(self, use_classifier):
        use_classifier(
            FakeClassifier(
                hate_speech={
                    "is_hate_speech": True,
                    "hate_score": 0.77,
                    "patterns": ["slur"],
                    "confidence": 0.95,
                    "detection_method": "ml",
                }
            )
        )

        assert tools.detect_hate_speech_patterns("some text") == {
            "detected": True,
            "score": 0.77,
            "patterns": ["slur"],
            "confidence": 0.95,
            "detection_method": "ml",
        }

    def test_ml_result_defaults_for_missing_keys(self, use_classifier):
        use_classifier(FakeClassifier(hate_speech={}))

        assert tools.detect_hate_speech_patterns("some text") == {
            "detected": False,
            "score": 0.0,
            "patterns": [],
            "confidence": 0.8,
            "detection_method": "ml",
        }

    def test_falls_back_to_keywords_when_ml_raises(self, use_classifier):
        use_classifier(FakeClassifier(raises=True))

        result = tools.detect_hate_speech_patterns("nazi supremacist")

        assert result["detection_method"] == "keyword"


class TestCheckPolicyViolations:
    def test_clean_content_has_no_violations(self):
        result = tools.check_policy_violations(
            "Nice photo of your garden", "comment", 0.9, 0.0
        )

        assert result == {"violations": [], "severity": "none", "flags": []}

    @pytest.mark.parametrize(
        "text,violation",
        [
            ("I hate those people", "hate_speech"),
            ("I will stalk you forever", "harassment"),
            ("someone should bomb it", "violence"),
        ],
    )
    def test_high_severity_violations(self, text, violation):
        result = tools.check_policy_violations(text, "post", 0.9, 0.0)

        assert violation in result["violations"]
        assert result["severity"] == "high"

    def test_spam_requires_two_indicators(self):
        single = tools.check_policy_violations("click here", "post", 0.9, 0.0)
        double = tools.check_policy_violations(
            "click here to buy now", "post", 0.9, 0.0
        )

        assert "spam" not in single["violations"]
        assert double["violations"] == ["spam"]
        assert double["severity"] == "medium"

    def test_sexual_content_is_medium_severity(self):
        result = tools.check_policy_violations("free porn links", "post", 0.9, 0.0)

        assert "sexual_content" in result["violations"]
        assert result["severity"] == "medium"

    def test_misinformation_adds_flag_without_severity(self):
        result = tools.check_policy_violations(
            "this is the secret truth about it", "post", 0.9, 0.0
        )

        assert result["violations"] == ["misinformation"]
        assert result["flags"] == ["potential_misinformation"]
        assert result["severity"] == "none"

    def test_self_harm_is_critical_and_urgent(self):
        result = tools.check_policy_violations(
            "I want to die tonight", "message", 0.9, 0.0
        )

        assert "self_harm" in result["violations"]
        assert result["severity"] == "critical"
        assert "urgent_review" in result["flags"]

    @pytest.mark.parametrize(
        "toxicity_score,expected_severity",
        [(0.85, "high"), (0.65, "medium"), (0.35, "low"), (0.2, "none")],
    )
    def test_severity_derived_from_toxicity_alone(
        self, toxicity_score, expected_severity
    ):
        result = tools.check_policy_violations(
            "just a message", "comment", 0.9, toxicity_score
        )

        assert result["violations"] == []
        assert result["severity"] == expected_severity

    def test_low_reputation_escalates_severity(self):
        text = "free porn links"
        trusted = tools.check_policy_violations(text, "post", 0.9, 0.0)
        untrusted = tools.check_policy_violations(text, "post", 0.1, 0.0)

        assert trusted["severity"] == "medium"
        assert untrusted["severity"] == "high"

    def test_low_reputation_escalates_low_to_medium(self):
        text = "this is the secret truth about it"
        trusted = tools.check_policy_violations(text, "post", 0.9, 0.35)
        untrusted = tools.check_policy_violations(text, "post", 0.1, 0.35)

        assert trusted["severity"] == "low"
        assert untrusted["severity"] == "medium"

    def test_low_reputation_does_not_escalate_without_violations(self):
        result = tools.check_policy_violations("just a message", "post", 0.1, 0.35)

        assert result["violations"] == []
        assert result["severity"] == "low"


class TestCheckSpamIndicators:
    def test_clean_content(self, make_user_profile):
        result = tools.check_spam_indicators(
            "Thanks for sharing this article", make_user_profile()
        )

        assert result == {"is_spam": False, "spam_score": 0.0, "indicators": []}

    def test_excessive_links(self, make_user_profile):
        text = "https://a.com https://b.com https://c.com https://d.com"

        result = tools.check_spam_indicators(text, make_user_profile())

        assert "excessive_links" in result["indicators"]
        assert result["spam_score"] == pytest.approx(0.3)

    def test_promotional_language_requires_three_words(self, make_user_profile):
        profile = make_user_profile()
        two = tools.check_spam_indicators("big sale and discount", profile)
        three = tools.check_spam_indicators("big sale, discount offer", profile)

        assert two["indicators"] == []
        assert three["indicators"] == ["promotional_content"]
        assert three["spam_score"] == pytest.approx(0.2)

    def test_repetitive_characters(self, make_user_profile):
        result = tools.check_spam_indicators("wooooooow nice", make_user_profile())

        assert result["indicators"] == ["repetitive_characters"]
        assert result["spam_score"] == pytest.approx(0.15)

    def test_new_account_with_links(self, make_user_profile):
        result = tools.check_spam_indicators(
            "check https://example.com", make_user_profile(account_age_days=2)
        )

        assert result["indicators"] == ["new_account_with_links"]
        assert result["spam_score"] == pytest.approx(0.25)

    def test_new_account_without_links_is_not_flagged(self, make_user_profile):
        result = tools.check_spam_indicators(
            "hello everyone", make_user_profile(account_age_days=2)
        )

        assert result["indicators"] == []

    def test_all_caps_long_text(self, make_user_profile):
        result = tools.check_spam_indicators(
            "THIS IS AN IMPORTANT ANNOUNCEMENT", make_user_profile()
        )

        assert result["indicators"] == ["all_caps"]
        assert result["spam_score"] == pytest.approx(0.1)

    def test_spam_score_is_capped_and_flagged(self, make_user_profile):
        text = (
            "BUY NOW CHEAP SALE DISCOUNT OFFERRRRRRR "
            "HTTPS://A.COM HTTPS://B.COM HTTPS://C.COM HTTPS://D.COM"
        )

        result = tools.check_spam_indicators(text, make_user_profile(account_age_days=1))

        assert result["is_spam"] is True
        assert result["spam_score"] == 1.0
        assert set(result["indicators"]) == {
            "excessive_links",
            "promotional_content",
            "repetitive_characters",
            "new_account_with_links",
            "all_caps",
        }


class TestCalculateUserReputation:
    def _calculate(self, **overrides):
        kwargs = {
            "current_score": 0.8,
            "total_posts": 50,
            "total_violations": 0,
            "previous_warnings": 0,
            "previous_suspensions": 0,
            "account_age_days": 30,
            "current_violation_severity": "none",
        }
        kwargs.update(overrides)
        return tools.calculate_user_reputation(**kwargs)

    def test_clean_profile_keeps_score(self):
        result = self._calculate()

        assert result["reputation_score"] == pytest.approx(0.8)
        assert result["tier"] == "trusted"
        assert result["risk_score"] == pytest.approx(0.2)
        assert result["trust_level"] == "high"

    @pytest.mark.parametrize(
        "severity,expected",
        [("critical", 0.5), ("high", 0.6), ("medium", 0.7), ("low", 0.75), ("none", 0.8)],
    )
    def test_violation_penalties(self, severity, expected):
        result = self._calculate(current_violation_severity=severity)

        assert result["reputation_score"] == pytest.approx(expected)

    def test_unknown_severity_has_no_penalty(self):
        result = self._calculate(current_violation_severity="unheard-of")

        assert result["reputation_score"] == pytest.approx(0.8)

    @pytest.mark.parametrize(
        "violations,expected", [(11, 0.65), (6, 0.7), (4, 0.8)]
    )
    def test_violation_rate_penalty(self, violations, expected):
        result = self._calculate(total_posts=50, total_violations=violations)

        assert result["reputation_score"] == pytest.approx(expected)

    def test_warning_and_suspension_penalties(self):
        result = self._calculate(previous_warnings=2, previous_suspensions=1)

        assert result["reputation_score"] == pytest.approx(0.55)

    @pytest.mark.parametrize(
        "age_days,expected", [(400, 0.85), (200, 0.83), (30, 0.8)]
    )
    def test_account_age_bonus(self, age_days, expected):
        result = self._calculate(account_age_days=age_days)

        assert result["reputation_score"] == pytest.approx(expected)

    def test_clean_activity_bonus(self):
        result = self._calculate(current_score=0.7, total_posts=150)

        assert result["reputation_score"] == pytest.approx(0.8)

    def test_score_is_clamped_to_range(self):
        floored = self._calculate(
            current_score=0.05,
            current_violation_severity="critical",
            previous_suspensions=3,
        )
        capped = self._calculate(
            current_score=1.0, total_posts=200, account_age_days=800
        )

        assert floored["reputation_score"] == 0.0
        assert capped["reputation_score"] == 1.0

    @pytest.mark.parametrize(
        "score,tier",
        [
            (0.9, "veteran"),
            (0.75, "trusted"),
            (0.55, "new_user"),
            (0.35, "flagged"),
            (0.15, "suspended"),
            (0.05, "banned"),
        ],
    )
    def test_tier_boundaries(self, score, tier):
        result = self._calculate(current_score=score)

        assert result["tier"] == tier

    def test_severe_violation_increases_risk_score(self):
        result = self._calculate(current_score=0.9, current_violation_severity="high")

        assert result["reputation_score"] == pytest.approx(0.7)
        assert result["risk_score"] == pytest.approx(0.5)

    def test_risk_score_is_capped_at_one(self):
        result = self._calculate(current_score=0.1, current_violation_severity="critical")

        assert result["risk_score"] == 1.0

    @pytest.mark.parametrize(
        "score,trust_level", [(0.9, "high"), (0.5, "medium"), (0.2, "low")]
    )
    def test_trust_levels(self, score, trust_level):
        assert self._calculate(current_score=score)["trust_level"] == trust_level


class TestIdGenerators:
    def test_content_id_format(self):
        assert re.fullmatch(r"CNT-\d{14}-\d{4}", tools.generate_content_id())

    def test_user_id_format(self):
        assert re.fullmatch(r"USR-\d{8}-\d{5}", tools.generate_user_id())

    def test_ids_are_unique_across_calls(self):
        ids = {tools.generate_content_id() for _ in range(20)}

        assert len(ids) > 1


class TestGetMlClassifier:
    def test_returns_the_lazily_imported_classifier(self, monkeypatch):
        import sys
        import types

        sentinel = object()
        module = types.ModuleType("src.ml.ml_classifier")
        module.get_ml_classifier = lambda: sentinel
        monkeypatch.setitem(sys.modules, "src.ml.ml_classifier", module)

        assert tools.get_ml_classifier() is sentinel

    def test_returns_none_when_classifier_import_fails(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if "ml_classifier" in name:
                raise ImportError("no ml stack installed")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        assert tools.get_ml_classifier() is None
