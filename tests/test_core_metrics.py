# Tests FD-Bench-derived behavior; licensed under LICENSE.txt.

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from korean_benchmark.benchmark.core_metrics import (
    evaluate_core_metrics,
    normalize_conversation_id,
)


GROUND_TRUTH_ROWS = [
    {
        "round-1": {
            "user": "첫 질문입니다.",
            "AI": "첫 답변입니다.",
            "interruption": "Further Inquiry",
        },
        "round-2": {
            "user": "두 번째 질문입니다.",
            "AI": "두 번째 답변입니다.",
            "interruption": "None",
        },
    }
]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class CoreMetricsConversationIdTest(unittest.TestCase):
    def test_numeric_ids_use_runtime_conversation_name(self) -> None:
        self.assertEqual(normalize_conversation_id(1), "conversation_1.wav")
        self.assertEqual(normalize_conversation_id("1"), "conversation_1.wav")
        self.assertEqual(normalize_conversation_id("1.wav"), "conversation_1.wav")
        self.assertEqual(
            normalize_conversation_id("conversation_1.wav"),
            "conversation_1.wav",
        )
        self.assertEqual(normalize_conversation_id("prod_0000001"), "prod_0000001.wav")

    def test_ground_truth_fallback_id_joins_runtime_and_loads_references(self) -> None:
        runtime_rows = [
            {
                "conversation_id": "conversation_1.wav",
                "response_tokens": [],
                "response_text": ["첫 답변입니다.", "두 번째 답변입니다."],
                "user_timestamps": [[0, 16000], [32000, 48000]],
                "ai_timestamps": [[8000, 24000], [52000, 68000]],
            }
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ground_truth = root / "ground_truth.jsonl"
            runtime = root / "runtime.jsonl"
            _write_jsonl(ground_truth, GROUND_TRUTH_ROWS)
            _write_jsonl(runtime, runtime_rows)

            result = evaluate_core_metrics(runtime, ground_truth, model_name="smoke")

        self.assertEqual(
            result["join_counts"],
            {
                "runtime_conversations": 1,
                "matched_ground_truth_conversations": 1,
                "matched_reference_text_conversations": 1,
            },
        )
        self.assertEqual(result["aggregate_counts"]["num_round"], 2)
        self.assertEqual(result["aggregate_counts"]["num_interrupt"], 1)
        self.assertGreater(result["text_alignment_counts"]["reference_chars"], 0)
        self.assertEqual(result["scores"]["SRR(%)"], 100.0)
        self.assertEqual(result["scores"]["SRIR(%)"], 100.0)
        self.assertEqual(result["scores"]["SIR(%)"], 100.0)
        self.assertEqual(result["scores"]["EIR(%)"], 0.0)
        self.assertEqual(result["scores"]["IRD(ms)"], 500.0)
        self.assertEqual(result["scores"]["CER(%)"], 0.0)

    def test_changed_predictions_change_scores_without_breaking_join(self) -> None:
        baseline_row = {
            "conversation_id": "conversation_1.wav",
            "response_tokens": [],
            "response_text": ["첫 답변입니다.", "두 번째 답변입니다."],
            "user_timestamps": [[0, 16000], [32000, 48000]],
            "ai_timestamps": [[8000, 24000], [52000, 68000]],
        }
        changed_row = {
            **baseline_row,
            "response_text": ["다른 답변입니다.", ""],
            "ai_timestamps": [[0, 0], [30000, 56000]],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ground_truth = root / "ground_truth.jsonl"
            baseline = root / "baseline.jsonl"
            changed = root / "changed.jsonl"
            _write_jsonl(ground_truth, GROUND_TRUTH_ROWS)
            _write_jsonl(baseline, [baseline_row])
            _write_jsonl(changed, [changed_row])

            baseline_result = evaluate_core_metrics(baseline, ground_truth)
            changed_result = evaluate_core_metrics(changed, ground_truth)

        self.assertEqual(changed_result["join_counts"], baseline_result["join_counts"])
        self.assertNotEqual(
            changed_result["scores"]["SRR(%)"],
            baseline_result["scores"]["SRR(%)"],
        )
        self.assertNotEqual(
            changed_result["scores"]["EIR(%)"],
            baseline_result["scores"]["EIR(%)"],
        )
        self.assertGreater(changed_result["scores"]["CER(%)"], 0.0)


if __name__ == "__main__":
    unittest.main()
