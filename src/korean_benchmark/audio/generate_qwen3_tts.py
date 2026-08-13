# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import hashlib
import json
import random
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from korean_benchmark.audio.compose import (
    compose_conversation,
    load_conversation,
    round_items,
    write_pcm16_mono,
)


def quality_error(audio: np.ndarray, sample_rate: int, text: str) -> str | None:
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size == 0 or sample_rate <= 0:
        return "empty_audio"
    duration = mono.size / sample_rate
    rms = float(np.sqrt(np.mean(np.square(mono.astype(np.float64)))))
    silence_ratio = float(np.mean(np.abs(mono) < 0.01))
    chars = len("".join(text.split()))
    chars_per_sec = chars / duration
    active = np.flatnonzero(np.abs(mono) >= 0.003)
    tail_release = duration if active.size == 0 else (mono.size - 1 - int(active[-1])) / sample_rate
    if rms < 0.003:
        return f"low_rms={rms:.6f}"
    if silence_ratio > 0.98:
        return f"high_silence_ratio={silence_ratio:.6f}"
    if duration < max(0.35, chars / 8.0):
        return f"too_short={duration:.3f}s"
    if duration > min(45.0, max(4.0, chars * 0.35 + 2.0)):
        return f"too_long={duration:.3f}s"
    if chars >= 12 and chars_per_sec < 1.1:
        return f"too_slow={chars_per_sec:.3f}cps"
    if chars >= 8 and chars_per_sec > 8.0:
        return f"too_fast={chars_per_sec:.3f}cps"
    if tail_release < 0.22:
        return f"tail_too_tight={tail_release:.3f}s"
    return None


def seed_for(text: str, attempt: int, seed: int) -> int:
    digest = hashlib.blake2b(f"{seed}\n{text}\n{attempt}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % (2**31 - 1)


def prepare_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    mono = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
    fade_samples = min(round(0.015 * sample_rate), mono.size)
    if fade_samples > 1:
        mono[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    return np.concatenate([mono, np.zeros(round(0.35 * sample_rate), dtype=np.float32)])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Korean FD-Bench input audio with Qwen3-TTS.")
    parser.add_argument("--reference", default="benchmark/reference.jsonl")
    parser.add_argument("--conversation-id", type=int, default=1)
    parser.add_argument("--reference-wav", required=True)
    parser.add_argument("--reference-text", default="")
    parser.add_argument("--icl", action="store_true", help="Use reference text as well as speaker embedding.")
    parser.add_argument("--model-id", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--difficulties", default="easy,medium,hard")
    parser.add_argument("--max-rounds", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=13)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.icl and not args.reference_text.strip():
        raise ValueError("--icl requires --reference-text")
    reference_wav = Path(args.reference_wav)
    if not reference_wav.exists():
        raise FileNotFoundError(reference_wav)

    from qwen_tts import Qwen3TTSModel

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = Qwen3TTSModel.from_pretrained(args.model_id, device_map=args.device, dtype=dtype)
    prompt = model.create_voice_clone_prompt(
        ref_audio=str(reference_wav),
        ref_text=args.reference_text,
        x_vector_only_mode=not args.icl,
    )

    record = load_conversation(Path(args.reference), args.conversation_id)
    rounds = round_items(record)
    if args.max_rounds > 0:
        rounds = rounds[: args.max_rounds]
        record = {key: value for key, value in rounds}
    output_dir = Path(args.output_dir)
    rounds_dir = output_dir / "rounds"
    rounds_dir.mkdir(parents=True, exist_ok=True)
    round_paths: list[Path] = []

    for index, (_, value) in enumerate(rounds, start=1):
        text = str(value["user"])
        last_error = "no_audio"
        for attempt in range(1, args.max_attempts + 1):
            attempt_seed = seed_for(text, attempt, args.seed)
            random.seed(attempt_seed)
            np.random.seed(attempt_seed)
            torch.manual_seed(attempt_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(attempt_seed)
            wavs, sample_rate = model.generate_voice_clone(
                text=[text],
                language=["Korean"],
                voice_clone_prompt=prompt,
                x_vector_only_mode=not args.icl,
                non_streaming_mode=True,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                max_new_tokens=384,
            )
            audio = prepare_audio(wavs[0], int(sample_rate))
            last_error = quality_error(audio, int(sample_rate), text) or ""
            if not last_error:
                path = rounds_dir / f"round_{index}.wav"
                sf.write(path, np.clip(audio, -1.0, 1.0), int(sample_rate), subtype="PCM_16")
                with wave.open(str(path), "rb") as wav:
                    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (24_000, 1, 2):
                        raise ValueError("Qwen3-TTS output must be 24 kHz mono PCM16")
                round_paths.append(path)
                break
        else:
            raise RuntimeError(f"round {index} failed quality gate: {last_error}")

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
