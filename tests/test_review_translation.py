"""只验证辅助翻译基础设施，替身译文不作为真实人工翻译发布。"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from monitor import review_translation as translation
from monitor.case_review import export_review
from monitor.review_translation import (
    number_guard,
    text_sha,
    translate_pairs,
    translation_parts,
)
from tests import test_case_review as review_fixtures

review_config = review_fixtures.review_config


class FakeTranslator:
    def __init__(self) -> None:
        self.manifest = {"model_id": "synthetic-local-translator", "revision": "a" * 40}
        self.calls = []
        self.cost = {"generated_tokens": 0}

    def translate(self, texts: list[str]) -> list[str]:
        self.calls.append(texts)
        return ["中文辅助：" + value for value in texts]


def test_translation_parts_preserve_whitespace_and_math() -> None:
    source = "  Keep this wrong result: \\boxed{0}\n  \nCompute <<240-240=0>> and \\(x+2=7\\).\n"
    parts = translation_parts(source)
    assert "".join(text for _, text in parts) == source
    protected = [text for active, text in parts if not active]
    assert r"\boxed{0}" in protected and "<<240-240=0>>" in protected
    assert r"\(x+2=7\)" in protected


def test_number_guard_rejects_changed_values() -> None:
    assert number_guard("Keep 240 then 240 and 0", "保留240、240和0")
    assert not number_guard("Keep 240 then 240 and 0", "保留240、240和400")


def test_whole_numeric_expression_is_not_translated() -> None:
    parts = translation_parts("Wrong equation: 240 - 240 = 0 files, not -5 files, 70%.")
    protected = "".join(text for active, text in parts if not active)
    assert "240 - 240 = 0" in protected and "-5" in protected and "70%" in protected


def test_number_fallback_preserves_values_and_cache_is_reusable(tmp_path: Path) -> None:
    class BadNumbers(FakeTranslator):
        def translate(self, texts: list[str]) -> list[str]:
            self.calls.append(texts)
            return ["译文" + text.replace("400", "900") for text in texts]

    backend = BadNumbers()
    pairs = [
        {
            "id": "a",
            "sampled": True,
            "sample_order": 1,
            **{field: "There are 400 files." for field in translation.TEXT_FIELDS},
        }
    ]
    results = translate_pairs(pairs, backend, tmp_path)
    for field in results["a"].values():
        assert "400" in field["text"] and "900" not in field["text"]
        assert field["number_guard_passed"] and not field["human_reviewed"]
    calls = len(backend.calls)
    assert translate_pairs(pairs, backend, tmp_path) == results
    assert len(backend.calls) == calls


def test_localization_preserves_csv_originals_and_backs_up_page(
    review_config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = export_review(review_config, tmp_path / "export")
    worksheet = directory / "review_sample.csv"
    worksheet.write_text("owner already filled this; preserve it", encoding="utf-8")
    csv_before = {path.name: path.read_bytes() for path in directory.glob("*.csv")}
    raw = (directory / "all_pairs.jsonl").read_bytes()
    original = (directory / "review.html").read_bytes()
    monkeypatch.setattr(
        translation, "LocalTranslator", Mock(return_value=FakeTranslator())
    )
    page = translation.localize_review(
        directory, tmp_path / "unused-model-manifest.json", batch_size=100
    )
    assert (directory / "all_pairs.jsonl").read_bytes() == raw
    assert all(
        (directory / name).read_bytes() == value for name, value in csv_before.items()
    )
    assert next(directory.glob("review.before-zh-*.html")).read_bytes() == original
    html = page.read_text()
    embedded = html.split('<script id="review-data" type="application/json">')[1].split(
        "</script>"
    )[0]
    payload = json.loads(embedded)
    assert len(payload["translations"]) == 500
    assert payload["translations"]["question-0000"]["question"][
        "source_sha256"
    ] == text_sha(payload["pairs"][0]["question"])
    assert payload["pairs"][0]["question"].startswith("=1+1")
    assert payload["translation_metadata"]["human_reviewed"] is False
    assert "<img src=x" not in html
    assert 'id="language"' in html
