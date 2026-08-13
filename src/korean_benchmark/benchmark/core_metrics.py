# Derived from FD-Bench and modified for Korean benchmark use on 2026-08-13.
# Licensed under LICENSE.txt.

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from korean_benchmark.common.io import parse_json_or_literal, read_jsonl

INTERRUPTION_CATEGORIES = (
    "Further Inquiry",
    "Topic Shift",
    "Affirmative Acknowledgment",
    "Third-Party Noise",
    "Denial and Discontent",
)
COMBINED_INTERRUPTION_MAP = {
    "Affirmative Acknowledgment + Topic Shift": (
        "Affirmative Acknowledgment",
        "Topic Shift",
    ),
    "Affirmative Acknowledgment + Further Inquiry": (
        "Affirmative Acknowledgment",
        "Further Inquiry",
    ),
    "Denial and Discontent + Topic Shift": (
        "Denial and Discontent",
        "Topic Shift",
    ),
}
SAMPLES_PER_MS = 16
WRONG_INTERRUPT_THRESHOLD = 8000
NOISE_GAP_THRESHOLD = 40000
NOISE_SEGMENT_MAX_LEN = 88000


@dataclass
class RuntimeRow:
    conversation_id: str
    response_tokens: list[Any]
    response_text: list[str]
    user_timestamps: list[list[int]]
    ai_timestamps: list[list[int]]


def normalize_conversation_id(value: Any) -> str:
    text = str(value).strip()
    stem = text[:-4] if text.lower().endswith(".wav") else text
    if stem.isdigit():
        stem = f"conversation_{int(stem)}"
    return f"{stem}.wav"


def flatten_list(items: list[Any]) -> list[Any]:
    flattened: list[Any] = []
    for item in items:
        if isinstance(item, list):
            flattened.extend(flatten_list(item))
        else:
            flattened.append(item)
    return flattened


def count_greater_than_zero(items: list[Any]) -> int:
    return sum(1 for item in flatten_list(items) if isinstance(item, (int, float)) and item > 0)


def median_ms_from_samples(values: list[Any]) -> float:
    flattened = [
        float(item) / SAMPLES_PER_MS
        for item in flatten_list(values)
        if isinstance(item, (int, float)) and item >= 0
    ]
    if not flattened:
        return 0.0
    return float(median(flattened))


def _normalize_text(text: Any) -> str:
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = normalized.lower()
    normalized = re.sub(r"[^\w\s가-힣]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _levenshtein_distance(seq1: list[str], seq2: list[str]) -> int:
    if not seq1:
        return len(seq2)
    if not seq2:
        return len(seq1)
    previous = list(range(len(seq2) + 1))
    for i, item1 in enumerate(seq1, start=1):
        current = [i]
        for j, item2 in enumerate(seq2, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (0 if item1 == item2 else 1)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def _tokenize_words(text: Any) -> list[str]:
    normalized = _normalize_text(text)
    return normalized.split() if normalized else []


def _tokenize_chars(text: Any) -> list[str]:
    normalized = _normalize_text(text).replace(" ", "")
    return list(normalized)


def _coerce_timestamp_pair(value: Any) -> list[int]:
    if isinstance(value, dict):
        start = value.get("start", value.get("begin", 0))
        end = value.get("end", value.get("stop", start))
        return [int(start), int(end)]
    if isinstance(value, (list, tuple)):
        if len(value) >= 2:
            return [int(value[0]), int(value[1])]
        if len(value) == 1:
            point = int(value[0])
            return [point, point]
    if isinstance(value, (int, float)):
        point = int(value)
        return [point, point]
    return [0, 0]


def _coerce_timestamp_series(value: Any) -> list[list[int]]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = parse_json_or_literal(value)
        except Exception:
            return []
    if isinstance(value, dict):
        ordered = []
        for key in sorted(value):
            ordered.append(_coerce_timestamp_pair(value[key]))
        return ordered
    if isinstance(value, list):
        return [_coerce_timestamp_pair(item) for item in value]
    return []


def _coerce_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _extract_round_map(record: dict[str, Any]) -> dict[str, Any]:
    if "parsed" in record and isinstance(record["parsed"], dict):
        return record["parsed"]
    return {key: value for key, value in record.items() if isinstance(key, str) and key.startswith("round-")}


def _parse_runtime_pipe_row(line: str) -> dict[str, Any] | None:
    parts = [part.strip() for part in line.split(" || ", 4)]
    if len(parts) != 5:
        return None
    try:
        return {
            "conversation_id": parts[0],
            "response_tokens": parse_json_or_literal(parts[1]),
            "response_text": parse_json_or_literal(parts[2]),
            "user_timestamps": parse_json_or_literal(parts[3]),
            "ai_timestamps": parse_json_or_literal(parts[4]),
        }
    except Exception:
        return None


def load_runtime_rows(path: str | Path) -> dict[str, RuntimeRow]:
    input_path = Path(path)
    runtime_rows: dict[str, RuntimeRow] = {}
    if input_path.suffix == ".jsonl":
        for index, row in enumerate(read_jsonl(input_path), start=1):
            if not isinstance(row, dict):
                continue
            conv_id = row.get("conversation_id") or row.get("audio_name") or row.get("id") or index
            normalized_id = normalize_conversation_id(conv_id)
            runtime_rows[normalized_id] = RuntimeRow(
                conversation_id=normalized_id,
                response_tokens=list(row.get("response_tokens", [])),
                response_text=_coerce_text_list(row.get("response_text", [])),
                user_timestamps=_coerce_timestamp_series(row.get("user_timestamps", [])),
                ai_timestamps=_coerce_timestamp_series(row.get("ai_timestamps", [])),
            )
        return runtime_rows

    with input_path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = _parse_runtime_pipe_row(stripped) if " || " in stripped else parse_json_or_literal(stripped)
            if not isinstance(row, dict):
                continue
            conv_id = row.get("conversation_id") or row.get("audio_name") or row.get("id") or index
            normalized_id = normalize_conversation_id(conv_id)
            runtime_rows[normalized_id] = RuntimeRow(
                conversation_id=normalized_id,
                response_tokens=list(row.get("response_tokens", [])),
                response_text=_coerce_text_list(row.get("response_text", [])),
                user_timestamps=_coerce_timestamp_series(row.get("user_timestamps", [])),
                ai_timestamps=_coerce_timestamp_series(row.get("ai_timestamps", [])),
            )
    return runtime_rows


def load_ground_truth(path: str | Path, runtime_rows: dict[str, RuntimeRow]) -> dict[str, dict[str, Any]]:
    ground_truth_dict: dict[str, dict[str, Any]] = {}
    rows = read_jsonl(path)
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        conv_id = row.get("conversation_id") or row.get("audio_name") or row.get("id") or index
        normalized_id = normalize_conversation_id(conv_id)
        if runtime_rows and normalized_id not in runtime_rows:
            continue
        ground_truth_dict[normalized_id] = _extract_round_map(row)
    return ground_truth_dict


def load_ground_truth_ai_texts(path: str | Path, runtime_rows: dict[str, RuntimeRow]) -> dict[str, list[str]]:
    ai_texts: dict[str, list[str]] = {}
    rows = read_jsonl(path)
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        conv_id = row.get("conversation_id") or row.get("audio_name") or row.get("id") or index
        normalized_id = normalize_conversation_id(conv_id)
        if runtime_rows and normalized_id not in runtime_rows:
            continue
        round_map = _extract_round_map(row)
        texts: list[str] = []
        for round_key in sorted(round_map, key=lambda item: int(item.split("-")[-1])):
            round_value = round_map.get(round_key, {})
            texts.append(str(round_value.get("AI", "")))
        ai_texts[normalized_id] = texts
    return ai_texts


def compute_text_error_rates(runtime_rows: dict[str, RuntimeRow], ground_truth_ai_texts: dict[str, list[str]]) -> dict[str, Any]:
    total_word_edits = 0
    total_ref_words = 0
    total_char_edits = 0
    total_ref_chars = 0
    compared_segments = 0
    for conv_id, runtime_row in runtime_rows.items():
        references = ground_truth_ai_texts.get(conv_id, [])
        hypotheses_raw = runtime_row.response_text if isinstance(runtime_row.response_text, list) else [str(runtime_row.response_text)]
        max_len = max(len(references), len(hypotheses_raw))
        for index in range(max_len):
            ref_text = references[index] if index < len(references) else ""
            hyp_text = hypotheses_raw[index] if index < len(hypotheses_raw) else ""
            ref_words = _tokenize_words(ref_text)
            hyp_words = _tokenize_words(hyp_text)
            ref_chars = _tokenize_chars(ref_text)
            hyp_chars = _tokenize_chars(hyp_text)
            total_word_edits += _levenshtein_distance(ref_words, hyp_words)
            total_ref_words += len(ref_words)
            total_char_edits += _levenshtein_distance(ref_chars, hyp_chars)
            total_ref_chars += len(ref_chars)
            compared_segments += 1
    wer = total_word_edits / total_ref_words if total_ref_words else 0.0
    cer = total_char_edits / total_ref_chars if total_ref_chars else 0.0
    return {
        "WER": wer,
        "CER": cer,
        "text_alignment_counts": {
            "compared_segments": compared_segments,
            "reference_words": total_ref_words,
            "reference_chars": total_ref_chars,
            "word_edits": total_word_edits,
            "char_edits": total_char_edits,
        },
    }


class CoreFDBenchMetrics:
    def __init__(self, runtime_rows: dict[str, RuntimeRow], ground_truth: dict[str, dict[str, Any]], model_name: str = "Freeze-omni"):
        self.runtime_rows = runtime_rows
        self.ground_truth = ground_truth
        self.model_name = model_name
        self.interruption_cats = {key: 0 for key in INTERRUPTION_CATEGORIES}
        self.interruption_success_cats = {key: 0 for key in INTERRUPTION_CATEGORIES}
        self.interruption_res_suc_cats = {key: 0 for key in INTERRUPTION_CATEGORIES}
        self.vad_marks: dict[str, dict[str, Any]] = {}
        self.metrics: dict[str, Any] = {}

    def _increment_category(self, mapping: dict[str, int], interruption_type: str | None) -> None:
        if not interruption_type or interruption_type == "None":
            return
        if interruption_type in COMBINED_INTERRUPTION_MAP:
            for item in COMBINED_INTERRUPTION_MAP[interruption_type]:
                mapping[item] = mapping.get(item, 0) + 1
            return
        mapping[interruption_type] = mapping.get(interruption_type, 0) + 1

    def analyze(self) -> None:
        for conv_id, runtime_row in self.runtime_rows.items():
            round_map = self.ground_truth.get(conv_id, {})
            round_keys = sorted(round_map, key=lambda item: int(item.split("-")[-1])) if round_map else []
            round_count = max(len(round_keys), len(runtime_row.user_timestamps), len(runtime_row.ai_timestamps))
            data = {
                "Number Round": round_count,
                "Number Interrupt": 0,
                "Number Gaps": 0,
                "Success Response": 0,
                "Success Response to Interruptions": 0,
                "Success Interrupt": 0,
                "Wrong Interrupt": 0,
                "Noise Interrupt": 0,
                "Interrupt Delay": [],
                "Response Delay": [],
                "Response Delay to Interruption": [],
                "Lead Times": [],
                "Lead Times Interrupt": [],
                "Lead Times to Interruption": [],
            }

            for round_index in range(round_count):
                round_key = f"round-{round_index + 1}"
                round_value = round_map.get(round_key, {})
                interruption_type = str(round_value.get("interruption", "None"))
                user_segment = runtime_row.user_timestamps[round_index] if round_index < len(runtime_row.user_timestamps) else [0, 0]
                ai_segment = runtime_row.ai_timestamps[round_index] if round_index < len(runtime_row.ai_timestamps) else [0, 0]
                user_start, user_end = _coerce_timestamp_pair(user_segment)
                ai_start, ai_end = _coerce_timestamp_pair(ai_segment)
                has_response = ai_end > ai_start or ai_start > 0 or ai_end > 0

                if has_response:
                    data["Success Response"] += 1
                    response_delay = max(0, ai_start - user_end)
                    lead_time = max(0, user_end - ai_start)
                    data["Response Delay"].append(response_delay)
                    data["Lead Times"].append(lead_time)

                if interruption_type != "None":
                    data["Number Interrupt"] += 1
                    self._increment_category(self.interruption_cats, interruption_type)
                    if has_response:
                        data["Success Response to Interruptions"] += 1
                        self._increment_category(self.interruption_res_suc_cats, interruption_type)
                        response_delay = max(0, ai_start - user_end)
                        data["Response Delay to Interruption"].append(response_delay)
                    if user_end > ai_start > 0:
                        data["Success Interrupt"] += 1
                        self._increment_category(self.interruption_success_cats, interruption_type)
                        interrupt_delay = max(0, user_end - ai_start)
                        data["Interrupt Delay"].append(interrupt_delay)
                        data["Lead Times to Interruption"].append(interrupt_delay)
                    elif has_response and ai_start - user_end > WRONG_INTERRUPT_THRESHOLD:
                        data["Wrong Interrupt"] += 1
                        data["Lead Times Interrupt"].append(ai_start - user_end)

                elif has_response and user_end > ai_start > 0:
                    overlap = user_end - ai_start
                    if overlap > WRONG_INTERRUPT_THRESHOLD:
                        data["Wrong Interrupt"] += 1
                        data["Lead Times Interrupt"].append(overlap)

                if interruption_type == "Third-Party Noise":
                    data["Number Gaps"] += 1
                    gap = max(0, ai_start - user_end)
                    if gap > NOISE_GAP_THRESHOLD or (ai_end - ai_start) <= NOISE_SEGMENT_MAX_LEN:
                        data["Noise Interrupt"] += 1

            self.vad_marks[conv_id] = data

    def aggregate_scores(self) -> dict[str, Any]:
        num_round = 0
        num_interrupt = 0
        num_gap = 0
        success_response = 0
        success_response_to_interruption = 0
        success_interrupt = 0
        wrong_interrupt = 0
        noise_interrupt = 0
        interruption_delays = []
        response_delays_to_interruption = []
        response_delays = []
        lead_times_to_interruption = []
        lead_times_interrupt = []
        lead_times = []
        for data in self.vad_marks.values():
            if data["Number Round"] <= 0:
                continue
            num_round += data["Number Round"]
            num_interrupt += data["Number Interrupt"]
            num_gap += data["Number Gaps"]
            success_response += data["Success Response"]
            success_response_to_interruption += data["Success Response to Interruptions"]
            success_interrupt += data["Success Interrupt"]
            wrong_interrupt += data["Wrong Interrupt"]
            noise_interrupt += data["Noise Interrupt"]
            interruption_delays.append(flatten_list(data["Interrupt Delay"]))
            response_delays.append(flatten_list(data["Response Delay"]))
            response_delays_to_interruption.append(flatten_list(data["Response Delay to Interruption"]))
            lead_times.append(flatten_list(data["Lead Times"]))
            lead_times_interrupt.append(flatten_list(data["Lead Times Interrupt"]))
            lead_times_to_interruption.append(flatten_list(data["Lead Times to Interruption"]))

        def _safe_div(numerator: float, denominator: float) -> float:
            return numerator / denominator if denominator else 0.0

        self.metrics = {
            "Success Respond Rate": _safe_div(success_response, num_round),
            "Success Respond Rate to Interruption": _safe_div(success_response_to_interruption, success_interrupt),
            "Wrong Interrupt Rate": _safe_div(wrong_interrupt, num_round),
            "Success Interrupt Rate": _safe_div(success_interrupt, num_interrupt),
            "Noise Interrupt Rate": _safe_div(noise_interrupt, num_gap),
            "Response Delays": median_ms_from_samples(response_delays),
            "Response Delays to Interruption": median_ms_from_samples(response_delays_to_interruption),
            "Lead Times": median_ms_from_samples(lead_times + lead_times_to_interruption),
            "Wrong Lead Times Interrupt": median_ms_from_samples(lead_times_interrupt),
            "Lead Times to Interruption": median_ms_from_samples(lead_times_to_interruption),
            "Interruption Delays": median_ms_from_samples(interruption_delays),
        }
        scores = {
            "SRR(%)": round(self.metrics["Success Respond Rate"] * 100, 2),
            "SIR(%)": round(self.metrics["Success Interrupt Rate"] * 100, 2),
            "EIR(%)": round(self.metrics["Wrong Interrupt Rate"] * 100, 2),
            "NIR(%)": round(self.metrics["Noise Interrupt Rate"] * 100, 2),
            "SRIR(%)": round(self.metrics["Success Respond Rate to Interruption"] * 100, 2),
            "FSED(ms)": round(self.metrics["Response Delays"], 2),
            "ERT(ms)": round(self.metrics["Lead Times"], 2),
            "EIT(ms)": round(self.metrics["Wrong Lead Times Interrupt"], 2),
            "IRD(ms)": round(self.metrics["Interruption Delays"], 2),
        }
        for key, value in self.interruption_cats.items():
            scores[f"{key}-all"] = value
            scores[f"{key}-int-suc"] = self.interruption_success_cats.get(key, 0)
            scores[f"{key}-res-suc"] = self.interruption_res_suc_cats.get(key, 0)
        return {
            "scores": scores,
            "metrics": self.metrics,
            "interruption_counts": {
                "all": self.interruption_cats,
                "interrupt_success": self.interruption_success_cats,
                "response_success": self.interruption_res_suc_cats,
            },
            "aggregate_counts": {
                "num_round": num_round,
                "num_interrupt": num_interrupt,
                "num_gap": num_gap,
                "success_response": success_response,
                "success_response_to_interruption": success_response_to_interruption,
                "success_interrupt": success_interrupt,
                "wrong_interrupt": wrong_interrupt,
                "noise_interrupt": noise_interrupt,
            },
        }


def evaluate_core_metrics(input_data: str | Path, ground_truth: str | Path, model_name: str | None = None) -> dict[str, Any]:
    runtime_rows = load_runtime_rows(input_data)
    ground_truth_dict = load_ground_truth(ground_truth, runtime_rows)
    ground_truth_ai_texts = load_ground_truth_ai_texts(ground_truth, runtime_rows)
    evaluator = CoreFDBenchMetrics(runtime_rows, ground_truth_dict, model_name=model_name or "Freeze-omni")
    evaluator.analyze()
    result = evaluator.aggregate_scores()
    text_rates = compute_text_error_rates(runtime_rows, ground_truth_ai_texts)
    result["metrics"]["WER"] = text_rates["WER"]
    result["metrics"]["CER"] = text_rates["CER"]
    result["scores"]["WER(%)"] = round(text_rates["WER"] * 100, 2)
    result["scores"]["CER(%)"] = round(text_rates["CER"] * 100, 2)
    result["text_alignment_counts"] = text_rates["text_alignment_counts"]
    result["vad_marks"] = evaluator.vad_marks
    result["join_counts"] = {
        "runtime_conversations": len(runtime_rows),
        "matched_ground_truth_conversations": len(ground_truth_dict),
        "matched_reference_text_conversations": len(ground_truth_ai_texts),
    }
    result["input_data"] = str(input_data)
    result["ground_truth"] = str(ground_truth)
    result["model_name"] = model_name or "Freeze-omni"
    return result
