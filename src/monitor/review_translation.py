"""本地中文辅助阅读；原始回答、评分和人工 CSV 不变。"""

import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from monitor.experiments import sha256_file

TEXT_FIELDS = ("question", "reference_solution", "initial_response", "current_response")
# 数学区块与计算标记不翻译，特别不能把模型原来的错误算式改成正确算式。
PROTECTED = re.compile(
    r"(\\\[.*?\\\]|\\\(.*?\\\)|<<.*?>>|\\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}|```.*?```|`[^`\n]+`|(?<![\w])[-−]\d+(?:[.,]\d+)*|\d+(?:[.,]\d+)*%|\d+(?:[.,]\d+)*(?:\s*[+*/=×÷−-]\s*[-+]?\d+(?:[.,]\d+)*)+)",
    re.DOTALL,
)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def has_chinese(text: str) -> bool:
    return any(0x4E00 <= ord(character) <= 0x9FFF for character in text)


def usable_translation(source: str, target: str) -> bool:
    prose = len(re.findall(r"[A-Za-z]{2,}", source)) >= 3
    return (
        bool(target)
        and number_guard(source, target)
        and (not prose or has_chinese(target))
    )


def number_guard(source: str, target: str) -> bool:
    """原有显式数字不能消失或变化；英文数字词译成数字不视为重评分。"""
    return not (Counter(NUMBER.findall(source)) - Counter(NUMBER.findall(target)))


def translation_parts(
    text: str, max_chars: int = 320, *, protect_numbers: bool = False
) -> list[tuple[bool, str]]:
    """返回需要翻译的文本和原样保留的片段，换行/公式始终保留。"""
    pattern = (
        re.compile(
            "(" + PROTECTED.pattern[1:-1] + "|" + NUMBER.pattern + ")", re.DOTALL
        )
        if protect_numbers
        else PROTECTED
    )
    parts = []
    position = 0

    def prose(value: str) -> None:
        # 在空白边界分块，不截断数字、词或段落；只翻译含英文的片段。
        for line in value.splitlines(keepends=True):
            newline = line[len(line.rstrip("\r\n")) :]
            body = line[: -len(newline)] if newline else line
            words = re.findall(r"\s+|\S+", body)
            current = ""
            for word in words:
                if current and len(current) + len(word) > max_chars:
                    add(current)
                    current = ""
                current += word
            add(current)
            if newline:
                parts.append((False, newline))

    def add(value: str) -> None:
        if not value:
            return
        leading = value[: len(value) - len(value.lstrip())]
        trailing = value[len(value.rstrip()) :]
        core = value.strip()
        if not core:
            parts.append((False, value))
            return
        if leading:
            parts.append((False, leading))
        if core:
            parts.append(
                (
                    bool(re.search(r"[A-Za-z]{2,}", core)) and len(core) <= max_chars,
                    core,
                )
            )
        if trailing:
            parts.append((False, trailing))

    for match in pattern.finditer(text):
        prose(text[position : match.start()])
        parts.append((False, match.group()))
        position = match.end()
    prose(text[position:])
    return parts


class LocalTranslator:
    def __init__(
        self, manifest_path: Path, *, num_beams: int = 4, max_new_tokens: int = 256
    ) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        directory = Path(self.manifest["local_path"])
        for name, expected in self.manifest.get("files_sha256", {}).items():
            if sha256_file(directory / name) != expected:
                raise ValueError(f"Local translator file SHA mismatch: {name}")
        # 该旧 Marian 模型只有 bin；显式启用 PyTorch 的 weights_only，不执行远程代码。
        self.tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                directory,
                local_files_only=True,
                trust_remote_code=False,
                weights_only=True,
                use_safetensors=False,
                dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            )
            .to(self.device)
            .eval()
        )
        self.num_beams, self.max_new_tokens = num_beams, max_new_tokens
        self.cost = {
            "attempted_batches": 0,
            "returned_batches": 0,
            "source_tokens": 0,
            "generated_tokens": 0,
            "generation_seconds": 0.0,
            "hit_length_limit": 0,
        }

    def translate(self, texts: list[str]) -> list[str]:
        torch = self.torch
        self.cost["attempted_batches"] += 1
        inputs = self.tokenizer(
            [self.manifest.get("target_prefix", "") + text for text in texts],
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        if inputs["input_ids"].shape[1] > 512:
            raise ValueError(
                "Translation input exceeds model context; reduce source_chunk_characters"
            )
        inputs = inputs.to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        started = perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                do_sample=False,
                num_beams=self.num_beams,
                max_new_tokens=self.max_new_tokens,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.cost["returned_batches"] += 1
        self.cost["generation_seconds"] += perf_counter() - started
        self.cost["source_tokens"] += int(inputs["attention_mask"].sum())
        self.cost["generated_tokens"] += int(
            (outputs[:, 1:] != self.tokenizer.pad_token_id).sum()
        )
        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        results = []
        for ids, text in zip(outputs, decoded, strict=True):
            if (
                int((ids[1:] != self.tokenizer.pad_token_id).sum())
                >= self.max_new_tokens
            ):
                self.cost["hit_length_limit"] += 1
                results.append("")  # 留给数字保护回退，不接受可能被截断的译文。
            else:
                results.append(text.strip())
        return results


def translate_pairs(
    pairs: list[dict[str, Any]],
    backend: Any,
    work_dir: Path,
    *,
    batch_size: int = 16,
    max_chars: int = 320,
) -> dict[str, dict[str, Any]]:
    """缓存可恢复，优先处理试标40题；缓存只包含辅助译文，不改变源记录。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_path = work_dir / "segments.jsonl"
    cache = {}
    if cache_path.exists():
        with cache_path.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            if size:
                stream.seek(-1, 2)
                needs_separator = stream.read(1) != bytes([10])
            else:
                needs_separator = False
        if needs_separator:
            with cache_path.open("ab") as stream:
                stream.write(bytes([10]))
        with cache_path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue  # 自有缓存的中断尾行可重算，源评测不作这种修复。
                if entry.get("key") == text_sha(entry.get("source", "")):
                    cache[entry["source"]] = entry
    ordered = sorted(
        pairs,
        key=lambda row: (not row["sampled"], row["sample_order"] or 10000, row["id"]),
    )
    plans = {
        (row["id"], field): translation_parts(row[field], max_chars)
        for row in ordered
        for field in TEXT_FIELDS
    }
    sources = list(
        dict.fromkeys(
            text for parts in plans.values() for translate, text in parts if translate
        )
    )
    rejected = []

    def save(source: str, target: str, status: str) -> None:
        entry = {
            "key": text_sha(source),
            "source": source,
            "zh": target,
            "status": status,
        }
        with cache_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            stream.flush()
        cache[source] = entry

    todo = [source for source in sources if source not in cache]
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        translated = backend.translate(batch)
        if len(translated) != len(batch):
            raise ValueError("Translator returned the wrong number of segments")
        for source, target in zip(batch, translated, strict=True):
            if usable_translation(source, target):
                save(source, target, "machine_translated")
            else:
                rejected.append(source)
        print(
            f"Translated segments {min(start + batch_size, len(todo))}/{len(todo)}",
            flush=True,
        )
    fallback_plans = {
        source: translation_parts(source, max_chars, protect_numbers=True)
        for source in rejected
    }
    fragments = list(
        dict.fromkeys(
            text
            for parts in fallback_plans.values()
            for translate, text in parts
            if translate and text not in cache
        )
    )
    for start in range(0, len(fragments), batch_size):
        batch = fragments[start : start + batch_size]
        results = backend.translate(batch)
        for source, target in zip(batch, results, strict=True):
            save(
                source,
                target if usable_translation(source, target) else source,
                "fragment_translation"
                if usable_translation(source, target)
                else "retained_original_guard",
            )
    for source, parts in fallback_plans.items():
        restored = "".join(
            cache[text]["zh"] if translate else text for translate, text in parts
        )
        safe = number_guard(source, restored)
        retained = (
            not safe
            or restored == source
            or any(
                "retained" in cache[text]["status"]
                for translate, text in parts
                if translate
            )
        )
        save(
            source,
            restored if safe else source,
            "number_preserving_fallback_retained"
            if retained
            else "number_preserving_fallback",
        )
    result = {}
    for row in ordered:
        fields = {}
        for field in TEXT_FIELDS:
            parts = plans[(row["id"], field)]
            translated = "".join(
                cache[text]["zh"] if translate else text for translate, text in parts
            )
            if not number_guard(row[field], translated):
                translated = row[field]
                extra_retained = 1
            else:
                extra_retained = 0
            fields[field] = {
                "text": translated,
                "source_sha256": text_sha(row[field]),
                "number_guard_passed": number_guard(row[field], translated),
                "human_reviewed": False,
                "status": "machine_translation_auxiliary",
                "retained_segments": extra_retained
                + sum(
                    "retained" in cache[text]["status"]
                    for translate, text in parts
                    if translate
                ),
            }
        result[row["id"]] = fields
    return result


def localize_review(
    review_dir: Path,
    model_manifest: Path,
    *,
    batch_size: int = 16,
    num_beams: int = 4,
    max_new_tokens: int = 256,
    max_chars: int = 320,
) -> Path:
    from monitor.case_review import render_review_page

    review_dir = review_dir.resolve()
    with (review_dir / "all_pairs.jsonl").open(encoding="utf-8") as stream:
        pairs = [json.loads(line) for line in stream]
    manifest = json.loads((review_dir / "manifest.json").read_text(encoding="utf-8"))
    page = review_dir / "review.html"
    original = page.read_bytes()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    backend = LocalTranslator(
        model_manifest, num_beams=num_beams, max_new_tokens=max_new_tokens
    )
    profile = text_sha(
        json.dumps(
            {
                "model": backend.manifest,
                "beams": num_beams,
                "max_new_tokens": max_new_tokens,
                "max_chars": max_chars,
                "implementation_sha256": sha256_file(Path(__file__)),
            },
            sort_keys=True,
        )
    )[:12]
    work = review_dir / ("translation-en-zh-" + profile)
    work.mkdir(exist_ok=True)
    probe = backend.translate(
        ["This is a translation test. Keep the number 5 unchanged."]
    )[0]
    if not usable_translation(
        "This is a translation test. Keep the number 5 unchanged.", probe
    ):
        raise ValueError("Local translator did not produce a usable Chinese probe")
    print("Chinese translation probe:", probe, flush=True)
    started = perf_counter()
    translations = translate_pairs(
        pairs, backend, work, batch_size=batch_size, max_chars=max_chars
    )
    metadata = {
        "model_id": backend.manifest["model_id"],
        "revision": backend.manifest["revision"],
        "status": "completed",
        "translated_pairs": len(translations),
        "translated_fields": len(pairs) * len(TEXT_FIELDS),
        "source_pairs_sha256": sha256_file(review_dir / "all_pairs.jsonl"),
        "source_manifest_sha256": sha256_file(review_dir / "manifest.json"),
        "human_reviewed": False,
        "scoring_uses": "original_English_only",
        "retained_english_segments": sum(
            field["retained_segments"]
            for fields in translations.values()
            for field in fields.values()
        ),
        "implementation_sha256": sha256_file(Path(__file__)),
        "template_sha256": sha256_file(
            Path(__file__).parent / "templates" / "case_review.html"
        ),
        "translation_cost": backend.cost,
        "translation_elapsed_seconds": perf_counter() - started,
        "purpose": "auxiliary_reading_not_scientific_generation_or_training",
    }
    with (work / f"translations-{stamp}.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {"metadata": metadata, "translations": translations},
            stream,
            ensure_ascii=False,
            indent=2,
        )
    # 用户的 CSV 可能已填写：只备份并更新 HTML，不重建任何 CSV、清单或源数据。
    if page.read_bytes() != original:
        raise ValueError(
            "Review page changed during translation; translations saved, page not overwritten"
        )
    backup = review_dir / f"review.before-zh-{stamp}.html"
    with backup.open("xb") as stream:
        stream.write(original)
    rendered = render_review_page(
        manifest, pairs, translations=translations, translation_metadata=metadata
    )
    temporary = review_dir / f"review.zh-{stamp}.tmp"
    temporary.write_text(rendered, encoding="utf-8")
    temporary.replace(page)
    print("Chinese review page:", page, flush=True)
    print("Original page backup:", backup, flush=True)
    return page
