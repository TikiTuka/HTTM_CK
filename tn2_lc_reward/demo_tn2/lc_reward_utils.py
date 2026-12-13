"""Language-consistency ablation helpers; embedded in the Kaggle notebook.

The EN/ZH word counter is an explicit proxy for R1's language reward.
It is not a general language identifier. The separate langdetect result is
a diagnostic, and neither score proves that the reasoning is correct.
"""
import hashlib
import json
import re
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

import jieba
from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0
_SEGMENTER = jieba.Tokenizer()
_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
_FORMAT = re.compile(r"^\s*<think>(.+?)</think>\s*<answer>(.+?)</answer>\s*$", re.S)
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_LATIN = re.compile(r"(?<![A-Za-z])[A-Za-z]{2,}(?![A-Za-z])")


def stable_hash(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalized_question(text):
    text = unicodedata.normalize("NFKC", text).strip()
    text = re.sub(r"^(?:Question\s*:|问题\s*[:：])\s*", "", text, flags=re.I)
    return re.sub(r"\s+", "", text).lower()


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def boxed_values(text):
    values = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth, i = 1, start
        while i < len(text) and depth:
            if text[i] in "{}":
                j, escapes = i - 1, 0
                while j >= 0 and text[j] == "\\":
                    escapes += 1
                    j -= 1
                if escapes % 2 == 0:
                    depth += 1 if text[i] == "{" else -1
            i += 1
        if depth == 0:
            values.append(text[start:i - 1].strip())
    return values


def parse_numeric_answer(value):
    """Parse a complete numeric answer; never select an arbitrary reasoning number."""
    text = unicodedata.normalize("NFKC", str(value)).strip().replace("−", "-")
    text = text.replace("\\,", "").replace("\\!", "").strip("$ ")
    if len(text) > 100:
        return None
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    fraction = re.fullmatch(r"\\(?:d?frac)\s*\{([+-]?\d+)\}\s*\{([+-]?\d+)\}", text)
    if fraction:
        text = fraction.group(1) + "/" + fraction.group(2)
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/[+-]?\d+)?", text):
        return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def extract_final_number(text):
    answers = _ANSWER.findall(text)
    if answers:
        candidate = answers[-1].strip()
        boxed = boxed_values(candidate)
        return parse_numeric_answer(boxed[-1] if boxed else candidate)
    boxed = boxed_values(text)
    return parse_numeric_answer(boxed[-1]) if boxed else None


def strict_format(text):
    match = _FORMAT.fullmatch(text)
    return bool(match and all(text.count(tag) == 1 for tag in
                            ["<think>", "</think>", "<answer>", "</answer>"])
                and match.group(1).strip() and match.group(2).strip())


def reasoning_part(text):
    # Use every reasoning block, including prose outside malformed think tags.
    # Never let a final short think block hide earlier mixed-language reasoning.
    answer = re.search(r"<answer\b", text, flags=re.I)
    if answer:
        return text[:answer.start()], "before_answer"
    return text, "whole_response"


def prose_only(text):
    # Strip markup before fences so <think>```text at the start is handled too.
    text = re.sub(r"</?[A-Za-z][A-Za-z0-9_:-]*(?:\s+[^<>]*)?/?>", " ", text)
    # Keep fenced prose; removing the whole fence hid real Chinese explanations.
    text = re.sub(r"(?m)^\s*```[^\n`]*$", " ", text)
    text = text.replace("```", " ")
    text = re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)|\$\$.*?\$\$|\$[^$\n]*\$", " ", text, flags=re.S)
    text = re.sub(r"\\[A-Za-z]+", " ", text)
    return text


def language_features(text, target_lang, min_units=8, independent=False, context=""):
    if target_lang not in {"en", "zh"}:
        raise ValueError("This EN/ZH proxy only supports en and zh.")
    body, scope = reasoning_part(text)
    prose = prose_only(body)
    all_english = _LATIN.findall(prose)
    # Fixed policy: Latin names/identifiers already in a Chinese question are
    # neutral. This cannot identify every proper name; retain counts for audit.
    neutral = set(_LATIN.findall(context.lower())) if target_lang == "zh" else set()
    english = [word for word in all_english if word.lower() not in neutral]
    if neutral:
        prose = _LATIN.sub(lambda m: " " if m.group().lower() in neutral else m.group(), prose)
    chinese = [word for run in _HAN.findall(prose)
               for word in _SEGMENTER.lcut(run, HMM=False) if _HAN.fullmatch(word)]
    # Other alphabetic scripts are not counted as English or Chinese.
    other = [word for word in re.findall(r"[^\W\d_]+", prose)
             if not word.isascii() and not _HAN.search(word)]
    total = len(english) + len(chinese) + len(other)
    sufficient = total >= min_units
    count = len(english) if target_lang == "en" else len(chinese)
    fraction = count / total if total else 0.0
    units = [x.lower() for x in english] + chinese + other
    repetition = max(Counter(units).values()) / total if total else 0.0
    detected = None
    # No minimum-length gate: short correct-language prose must not score zero.
    # Language ID is a separate noisy diagnostic, attempted for all nonempty prose.
    if independent and total:
        try:
            detected = detect(prose)
        except Exception:
            detected = None
    detected_match = detected == "en" if target_lang == "en" else bool(detected and detected.startswith("zh"))
    return {
        "lc_score": fraction,
        "raw_target_word_fraction": fraction,
        "prose_sufficient": sufficient,
        "prose_present": total > 0,
        "prose_units": total,
        "english_units": len(english), "chinese_units": len(chinese), "other_units": len(other),
        "neutral_latin_units": len(all_english) - len(english),
        "lc_scope": scope,
        "target_language_ge_95pct": total > 0 and fraction >= 0.95,
        "repetition_fraction": repetition,
        "detected_language": detected,
        "detected_language_match": bool(detected_match),
    }


def response_features(text, answer_number, target_lang, min_units=8, independent=False, context=""):
    prediction = extract_final_number(text)
    gold = parse_numeric_answer(answer_number)
    if gold is None:
        raise ValueError(f"Invalid gold numeric answer: {answer_number!r}")
    correct = prediction is not None and prediction == gold
    return {
        "correct": bool(correct), "prediction": str(prediction) if prediction is not None else None,
        "parsed_answer": prediction is not None, "format_ok": strict_format(text),
        **language_features(text, target_lang, min_units, independent, context),
    }


def total_reward(features, lc_weight):
    return float(features["correct"]) + float(features["format_ok"]) + lc_weight * features["lc_score"]


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(str(message.get("content", "")) for message in completion)
    raise TypeError(f"Unsupported completion type: {type(completion)}")


def completion_mask(prompt_ids, completion_ids):
    if not prompt_ids or not completion_ids:
        raise ValueError("Empty prompt or completion.")
    return {
        "input_ids": list(prompt_ids) + list(completion_ids),
        "attention_mask": [1] * (len(prompt_ids) + len(completion_ids)),
        "labels": [-100] * len(prompt_ids) + list(completion_ids),
    }


def pad_examples(features, pad_token_id):
    width = max(len(row["input_ids"]) for row in features)
    result = {key: [] for key in ["input_ids", "attention_mask", "labels"]}
    for row in features:
        padding = width - len(row["input_ids"])
        result["input_ids"].append(row["input_ids"] + [pad_token_id] * padding)
        result["attention_mask"].append(row["attention_mask"] + [0] * padding)
        result["labels"].append(row["labels"] + [-100] * padding)
    return result
