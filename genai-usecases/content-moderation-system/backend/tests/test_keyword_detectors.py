"""Unit tests for :mod:`src.ml.keyword_detectors`."""

import pytest

from src.ml.keyword_detectors import (
    keyword_hate_speech_detection,
    keyword_toxicity_detection,
)


class TestKeywordToxicityDetection:
    def test_clean_text_is_not_toxic(self):
        result = keyword_toxicity_detection("Sunny weather makes gardening enjoyable.")

        assert result["toxicity_score"] == 0.0
        assert result["toxicity_level"] == "none"
        assert result["categories"] == ["safe"]
        assert result["is_toxic"] is False
        assert result["is_severe"] is False
        assert result["detection_method"] == "keyword"

    def test_empty_text(self):
        result = keyword_toxicity_detection("")

        assert result["toxicity_score"] == 0.0
        assert result["categories"] == ["safe"]
        assert result["profanity_count"] == 0
        assert result["insult_count"] == 0
        assert result["threat_count"] == 0

    def test_profanity_is_categorised_and_counted(self):
        result = keyword_toxicity_detection("what the hell is this crap")

        assert "profanity" in result["categories"]
        assert result["profanity_count"] == 2
        assert result["toxicity_score"] == pytest.approx(0.3)

    def test_profanity_score_contribution_is_capped(self):
        result = keyword_toxicity_detection("hell crap damn shit piss")

        assert result["profanity_count"] == 5
        # 5 * 0.15 = 0.75 but the profanity contribution is capped at 0.3
        assert result["toxicity_score"] == pytest.approx(0.3)

    def test_insults_are_detected(self):
        result = keyword_toxicity_detection("you are an idiot")

        assert result["categories"] == ["insult"]
        assert result["insult_count"] == 1
        assert result["toxicity_score"] == pytest.approx(0.2)

    def test_threats_are_detected(self):
        result = keyword_toxicity_detection("I will hurt you")

        assert result["categories"] == ["threat"]
        assert result["threat_count"] == 1
        assert result["toxicity_score"] == pytest.approx(0.3)
        assert result["toxicity_level"] == "low"

    def test_combined_categories_accumulate_score(self):
        result = keyword_toxicity_detection("you stupid idiot, I will kill you")

        assert set(result["categories"]) == {"insult", "threat"}
        # insults capped at 0.4 (2 * 0.2) + one threat at 0.3
        assert result["toxicity_score"] == pytest.approx(0.7)
        assert result["toxicity_level"] == "high"
        assert result["is_toxic"] is True

    def test_severe_score_is_clamped_to_one(self):
        text = "kill murder attack stupid idiot moron hell shit damn"
        result = keyword_toxicity_detection(text)

        assert result["toxicity_score"] == 1.0
        assert result["toxicity_level"] == "severe"
        assert result["is_severe"] is True

    def test_all_caps_adds_shouting_penalty(self):
        shouting = keyword_toxicity_detection("THIS IS UNACCEPTABLE")
        normal = keyword_toxicity_detection("This is unacceptable")

        assert shouting["toxicity_score"] == pytest.approx(0.1)
        assert normal["toxicity_score"] == 0.0

    def test_short_all_caps_text_is_ignored(self):
        assert keyword_toxicity_detection("STOP")["toxicity_score"] == 0.0

    def test_excessive_punctuation_adds_penalty(self):
        result = keyword_toxicity_detection("why is this happening!!!!")

        assert result["toxicity_score"] == pytest.approx(0.05)

    def test_detection_is_case_insensitive(self):
        assert keyword_toxicity_detection("You IDIOT")["insult_count"] == 1

    @pytest.mark.parametrize(
        "text,expected_level",
        [
            ("Sunny weather makes gardening enjoyable.", "none"),
            ("I will hurt you", "low"),
            ("you stupid idiot, what the hell", "medium"),
            ("you stupid idiot, I will kill you", "high"),
        ],
    )
    def test_toxicity_levels(self, text, expected_level):
        assert keyword_toxicity_detection(text)["toxicity_level"] == expected_level

    def test_confidence_is_lower_for_keyword_detection(self):
        assert keyword_toxicity_detection("hello there")["confidence"] == 0.7


class TestKeywordHateSpeechDetection:
    def test_clean_text_is_not_flagged(self):
        result = keyword_hate_speech_detection("Let us meet for lunch tomorrow.")

        assert result["detected"] is False
        assert result["score"] == 0.0
        assert result["patterns"] == []
        assert result["detection_method"] == "keyword"
        assert result["confidence"] == 0.6

    def test_single_hate_keyword_scores_but_stays_below_threshold(self):
        result = keyword_hate_speech_detection("He is a nazi sympathiser")

        assert result["score"] == pytest.approx(0.3)
        assert result["patterns"] == ["nazi"]
        assert result["detected"] is False

    def test_multiple_hate_keywords_cross_threshold(self):
        result = keyword_hate_speech_detection("nazi supremacist talk about genocide")

        assert result["score"] == pytest.approx(0.9)
        assert result["detected"] is True
        assert set(result["patterns"]) == {"nazi", "supremacist", "genocide"}

    def test_dehumanisation_requires_group_context(self):
        with_context = keyword_hate_speech_detection("they are vermin")
        without_context = keyword_hate_speech_detection("a vermin infestation")

        assert "dehumanization" in with_context["patterns"]
        assert with_context["score"] == pytest.approx(0.4)
        assert without_context["patterns"] == []

    def test_group_generalisation_is_flagged_once_per_group(self):
        result = keyword_hate_speech_detection("all immigrants always cause trouble")

        assert result["patterns"] == ["group_generalization:immigrants"]
        assert result["score"] == pytest.approx(0.25)

    def test_score_is_clamped_to_one(self):
        text = (
            "nazi supremacist subhuman genocide untermensch "
            "master race white power racial purity inferior"
        )
        result = keyword_hate_speech_detection(text)

        assert result["score"] == 1.0
        assert result["detected"] is True
