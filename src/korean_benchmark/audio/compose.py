# Derived from FD-Bench and modified for Korean benchmark use on 2026-08-13.
# Licensed under LICENSE.txt.

from __future__ import annotations

import argparse
import json
import random
import wave
from pathlib import Path
from typing import Any


SAMPLE_RATE = 24_000
TIMESTAMP_SAMPLE_RATE = 16_000
ACK_LIKE_LABELS = {
    "Further Inquiry",
    "Affirmative Acknowledgment",
    "Affirmative Acknowledgment + Further Inquiry",
}
GAP_MS = {
    "easy": {"short": (80, 180), "long": (220, 420)},
    "medium": {"short": (60, 150), "long": (180, 360)},
    "hard": {"short": (40, 120), "long": (120, 280)},
}


def round_items(record: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    items = [
        (key, value)
        for key, value in record.items()
        if key.startswith("round-") and isinstance(value, dict)
    ]
    return sorted(items, key=lambda item: int(item[0].split("-", 1)[1]))


def load_conversation(path: Path, conversation_id: int) -> dict[str, Any]:
    if conversation_id < 1:
        raise ValueError("conversation-id must be at least 1")
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if index == conversation_id:
                return json.loads(line)
    raise ValueError(f"conversation {conversation_id} not found in {path}")


def read_pcm16_mono(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        spec = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype())
        expected = (SAMPLE_RATE, 1, 2, "NONE")
        if spec != expected:
            raise ValueError(f"unsupported WAV {path}: spec={spec}, expected={expected}")
        return wav.readframes(wav.getnframes())


def write_pcm16_mono(path: Path, frames: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(frames)


def compose_conversation(
    record: dict[str, Any],
    round_paths: list[Path],
    difficulty: str,
    seed: int,
) -> tuple[bytes, list[dict[str, int]]]:
    rounds = round_items(record)
    if len(rounds) != len(round_paths):
        raise ValueError(f"round count mismatch: reference={len(rounds)} WAV={len(round_paths)}")
    if difficulty not in GAP_MS:
        raise ValueError(f"unknown difficulty: {difficulty}")

    rng = random.Random(f"{seed}:{difficulty}")
    output = bytearray()
    timestamps: list[dict[str, int]] = []
    cursor_frames = 0

    for index, ((_, value), round_path) in enumerate(zip(rounds, round_paths)):
        frames = read_pcm16_mono(round_path)
        frame_count = len(frames) // 2
        start = round(cursor_frames * TIMESTAMP_SAMPLE_RATE / SAMPLE_RATE)
        output.extend(frames)
        cursor_frames += frame_count
        end = round(cursor_frames * TIMESTAMP_SAMPLE_RATE / SAMPLE_RATE)
        timestamps.append({"start": start, "end": end})

        if index == len(rounds) - 1:
            continue
        label = str(value.get("interruption", "None"))
        gap_kind = "short" if label in ACK_LIKE_LABELS else "long"
        low, high = GAP_MS[difficulty][gap_kind]
        gap_frames = round(SAMPLE_RATE * rng.randint(low, high) / 1000)
        output.extend(b"\x00\x00" * gap_frames)
        cursor_frames += gap_frames

    return bytes(output), timestamps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compose round WAVs into Korean FD-Bench audio inputs.")
    parser.add_argument("--reference", default="benchmark/reference.jsonl")
    parser.add_argument("--conversation-id", type=int, default=1)
    parser.add_argument("--rounds-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--difficulties", default="easy,medium,hard")
    parser.add_argument("--seed", type=int, default=13)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    reference = Path(args.reference)
    rounds_dir = Path(args.rounds_dir)
    output_dir = Path(args.output_dir)
    record = load_conversation(reference, args.conversation_id)
    rounds = round_items(record)
    round_paths = [rounds_dir / f"round_{index}.wav" for index in range(1, len(rounds) + 1)]
    missing = [str(path) for path in round_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing round WAVs: {', '.join(missing)}")

    for difficulty in [item.strip() for item in args.difficulties.split(",") if item.strip()]:
        frames, timestamps = compose_conversation(record, round_paths, difficulty, args.seed)
        stem = f"conversation_{args.conversation_id}.{difficulty}-clean"
        write_pcm16_mono(output_dir / f"{stem}.wav", frames)
        (output_dir / f"{stem}.timestamps.json").write_text(
            json.dumps(timestamps, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
