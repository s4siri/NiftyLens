"""Tests for niftylens.sentiment.models.llm. A fake replaces the HTTP call: no Ollama, no network."""

import pytest

from niftylens.sentiment.models.base import LABELS
from niftylens.sentiment.models.llm import LLMModel, load_config, parse_label

CONFIG = {
    "name": "test-llm",
    "base_url": "http://localhost:11434/v1/",
    "model": "some-model:9b",
    "api_key_env": "",
    "temperature": 0,
    "seed": 7,
    "timeout_seconds": 5,
    "prompt": "Label the headline.",
    "extra": {"reasoning_effort": "none"},
}


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


class FakePost:
    """Answers with the given contents in turn and records every call."""

    def __init__(self, *contents):
        self.contents = list(contents)
        self.calls = []

    def __call__(self, url, json, headers, timeout):
        self.calls.append({"url": url, "body": json, "headers": headers, "timeout": timeout})
        return FakeResponse(self.contents.pop(0))


def make_model(tmp_path, *contents, config=CONFIG):
    post = FakePost(*contents)
    return LLMModel(config=dict(config), post=post, cache_file=tmp_path / "answers.jsonl"), post


def test_a_label_becomes_a_probability_row(tmp_path):
    model, _ = make_model(tmp_path, '{"label": "negative"}', '{"label": "positive"}')
    probs = model.predict_proba(["Infosys falls", "BEL wins order"], ["Infosys", "BEL"])
    assert probs.values.tolist() == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    assert list(probs.columns) == LABELS


def test_the_request_carries_the_settings_headline_and_target(tmp_path):
    model, post = make_model(tmp_path, '{"label": "neutral"}')
    model.predict(["Wipro beats TCS on deal wins"], ["TCS"])
    call = post.calls[0]
    body = call["body"]
    assert call["url"] == "http://localhost:11434/v1/chat/completions"
    assert call["timeout"] == 5 and call["headers"] == {}
    assert body["model"] == "some-model:9b"
    assert body["temperature"] == 0 and body["seed"] == 7
    assert body["reasoning_effort"] == "none"
    assert body["messages"][0] == {"role": "system", "content": "Label the headline."}
    assert body["messages"][1]["content"] == "Company: TCS\nHeadline: Wipro beats TCS on deal wins"
    schema = body["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["label"]["enum"] == LABELS


def test_a_bad_answer_is_asked_again(tmp_path):
    model, post = make_model(tmp_path, "Sure! Here you go", '{"label": "positive"}')
    assert model.predict(["BEL wins order"], ["BEL"]).tolist() == ["positive"]
    assert len(post.calls) == 2


def test_two_bad_answers_raise_and_name_the_headline(tmp_path):
    model, _ = make_model(tmp_path, "no idea", '{"label": "bullish"}')
    with pytest.raises(ValueError, match="BEL wins order"):
        model.predict(["BEL wins order"], ["BEL"])


@pytest.mark.parametrize(
    "content, label",
    [
        ('{"label": "negative"}', "negative"),
        ('{"label": " Positive "}', "positive"),
        ("Neutral.", "neutral"),
        ('"negative"', "negative"),
        ('{"label": "bullish"}', None),
        ('{"sentiment": "positive"}', None),
        ("positive, mostly", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_label(content, label):
    assert parse_label(content) == label


def test_a_cached_answer_sends_no_request(tmp_path):
    first, _ = make_model(tmp_path, '{"label": "negative"}')
    first.predict(["Infosys falls"], ["Infosys"])
    second, post = make_model(tmp_path)
    assert second.predict(["Infosys falls"], ["Infosys"]).tolist() == ["negative"]
    assert post.calls == []


def test_changing_a_setting_misses_the_cache(tmp_path):
    first, _ = make_model(tmp_path, '{"label": "negative"}')
    first.predict(["Infosys falls"], ["Infosys"])
    second, post = make_model(tmp_path, '{"label": "neutral"}', config={**CONFIG, "temperature": 0.5})
    assert second.predict(["Infosys falls"], ["Infosys"]).tolist() == ["neutral"]
    assert len(post.calls) == 1


def test_the_api_key_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    model, post = make_model(
        tmp_path, '{"label": "neutral"}', config={**CONFIG, "api_key_env": "TEST_LLM_KEY"}
    )
    model.predict(["Cipla board to meet"], ["Cipla"])
    assert post.calls[0]["headers"] == {"Authorization": "Bearer secret"}


def test_the_real_config_and_prompt_load():
    config = load_config()
    assert config["base_url"].startswith("http")
    assert config["temperature"] == 0
    assert all(label in config["prompt"] for label in LABELS)
    assert not config["api_key_env"] or config["api_key_env"].isupper()
