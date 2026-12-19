"""Basic tests for the shared NLP preprocessing function."""
import pytest

from src.preprocessing import preprocess_text


def test_preprocessing_normalizes_case_and_removes_punctuation():
    result = preprocess_text("BREAKING! The runners are running quickly.")
    assert result == "break runner run quick"


def test_preprocessing_removes_urls_and_html():
    result = preprocess_text(
        "Visit https://example.com <b>official</b> updates today"
    )
    assert "https" not in result
    assert "example" not in result
    assert "official" in result


def test_empty_text_returns_empty_string():
    assert preprocess_text("") == ""


def test_non_string_input_is_rejected():
    with pytest.raises(TypeError):
        preprocess_text(None)
