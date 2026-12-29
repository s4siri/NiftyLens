"""Zero-shot sentiment from an LLM behind an OpenAI-compatible chat endpoint.

Settings are in configs/llm.toml and the prompt in configs/llm_prompt.txt, which
follows docs/labelling_guide.md. Every answer is cached in data/cache/llm/,
keyed on the full request, so a rerun sends no requests and gives the same labels;
changing the model, prompt or any setting makes a new key.

Try it on a few headlines with:  uv run python -m niftylens.sentiment.models.llm
"""

import hashlib
import json
import os
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import requests

from niftylens.sentiment.models.base import LABELS, SentimentModel

REPO = Path(__file__).resolve().parents[4]
CONFIG_FILE = REPO / "configs" / "llm.toml"
CACHE_FILE = REPO / "data" / "cache" / "llm" / "answers.jsonl"
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": LABELS}},
    "required": ["label"],
    "additionalProperties": False,
}


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Return the [llm] section of llm.toml, with the prompt file read into "prompt"."""
    with open(path, "rb") as f:
        config = tomllib.load(f)["llm"]
    config["prompt"] = (REPO / config["prompt_file"]).read_text().strip()
    return config


def parse_label(content: str | None) -> str | None:
    """The label in {"label": ...}, or a bare one-word answer; None if neither."""
    text = (content or "").strip()
    try:
        answer = json.loads(text)
    except json.JSONDecodeError:
        answer = text.strip(' ."').lower()
    if isinstance(answer, dict):
        answer = str(answer.get("label", "")).strip().lower()
    return answer if answer in LABELS else None


class LLMModel(SentimentModel):
    def __init__(
        self, config: dict | None = None, post: Callable = requests.post, cache_file: Path = CACHE_FILE
    ):
        self.config = load_config() if config is None else config
        self.name = self.config["name"]
        self.post = post
        self.cache_file = cache_file
        self.cache = self._read_cache()

    def _predict_proba(self, headlines: list[str], targets: list[str]) -> pd.DataFrame:
        labels = [self.label(h, t) for h, t in zip(headlines, targets)]
        return pd.DataFrame([[float(label == c) for c in LABELS] for label in labels], columns=LABELS)

    def request_body(self, headline: str, target: str) -> dict:
        return {
            "model": self.config["model"],
            "messages": [
                {"role": "system", "content": self.config["prompt"]},
                {"role": "user", "content": f"Company: {target}\nHeadline: {headline}"},
            ],
            "temperature": self.config["temperature"],
            "seed": self.config["seed"],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "sentiment", "schema": ANSWER_SCHEMA, "strict": True},
            },
            **self.config.get("extra", {}),
        }

    def label(self, headline: str, target: str) -> str:
        """Ask once, and once more if the answer is not a valid label; raise if it still isn't."""
        body = self.request_body(headline, target)
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        for _ in range(2):
            content = self._ask(body)
            label = parse_label(content)
            if label is not None:
                self._save(key, label, headline, target)
                return label
        raise ValueError(f"{self.name} gave no valid label for {target!r} in {headline!r}: {content!r}")

    def _ask(self, body: dict) -> str | None:
        headers = {}
        if self.config.get("api_key_env"):
            headers["Authorization"] = f"Bearer {os.environ[self.config['api_key_env']]}"
        url = self.config["base_url"].rstrip("/") + "/chat/completions"
        response = self.post(url, json=body, headers=headers, timeout=self.config["timeout_seconds"])
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def _read_cache(self) -> dict[str, str]:
        if not self.cache_file.exists():
            return {}
        rows = [json.loads(line) for line in self.cache_file.read_text().splitlines() if line]
        return {row["key"]: row["label"] for row in rows}

    def _save(self, key: str, label: str, headline: str, target: str) -> None:
        self.cache[key] = label
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "key": key,
            "label": label,
            "model": self.config["model"],
            "target": target,
            "headline": headline,
        }
        with open(self.cache_file, "a") as f:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    examples = [
        ("Infosys shares fall 5% after weak guidance", "Infosys"),
        ("BEL bags Rs 1,200 crore order from defence ministry", "BEL"),
        ("Cipla board to meet on 12 May to consider results", "Cipla"),
        ("Wipro beats TCS on deal wins", "TCS"),
    ]
    model = LLMModel()
    for headline, target in examples:
        start = time.perf_counter()
        label = model.label(headline, target)
        print(f"{time.perf_counter() - start:5.1f}s  {label:8s}  {target}: {headline}")


if __name__ == "__main__":
    main()
