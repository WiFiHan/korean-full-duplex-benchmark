# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROMPTSPEECH_DIR = DATA_DIR / "promptspeech"
TTS_OUTPUT_DIR = DATA_DIR / "tts_output"
MODEL_INPUT_DIR = DATA_DIR / "model_input"
CACHE_DIR = DATA_DIR / "cache"
BENCHMARK_DATA_DIR = DATA_DIR / "benchmark_runs"

SMOKE_LOG_DIR = LOGS_DIR / "smoke"
BENCHMARK_LOG_DIR = LOGS_DIR / "benchmark"
DATA_GEN_LOG_DIR = LOGS_DIR / "data_gen"
TTS_LOG_DIR = LOGS_DIR / "tts"
JUDGE_LOG_DIR = LOGS_DIR / "judge"


def project_path(*parts: str | Path) -> Path:
    return PROJECT_ROOT.joinpath(*map(str, parts))


def ensure_project_dirs() -> None:
    for directory in (
        CONFIG_DIR,
        PROMPTS_DIR,
        SCRIPTS_DIR,
        SRC_DIR,
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        PROMPTSPEECH_DIR,
        TTS_OUTPUT_DIR,
        MODEL_INPUT_DIR,
        CACHE_DIR,
        BENCHMARK_DATA_DIR,
        LOGS_DIR,
        SMOKE_LOG_DIR,
        DATA_GEN_LOG_DIR,
        TTS_LOG_DIR,
        BENCHMARK_LOG_DIR,
        JUDGE_LOG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == PROJECT_ROOT.name:
        return PROJECT_ROOT.parent / path
    return PROJECT_ROOT / path
