# Korean Full-Duplex Benchmark

Public release of the Korean Full-Duplex benchmark and its evaluation script.
The benchmark contains 300 logical conversations, 1,350 rounds, and
2,700 reference utterances across 36 TTS, difficulty, and noise variants.

It covers interruption handling, backchanneling, turn-taking, overlapping
speech, and delayed responses.

## Metrics

- `SRR`: Success Reply Rate
- `SRIR`: Success Reply to Interrupt Rate
- `SIR`: Success Interrupt Rate
- `EIR`: Early Interrupt Rate
- `IRD`: Interrupt Response Delay

The evaluator also reports `NIR`, `FSED`, `ERT`, `EIT`, `WER`, and `CER`.

## Input

`benchmark/reference.jsonl` contains the 300 Korean conversations. Generate
Qwen3-TTS input WAVs with a voice reference that you are allowed to use:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-tts.txt
PYTHONPATH=src .venv/bin/python -m korean_benchmark.audio.generate_qwen3_tts \
  --reference-wav examples/audio/rounds/round_1.wav \
  --output-dir generated
```

`examples/audio/` contains one existing benchmark conversation in clean easy,
medium, and hard variants. The included round WAVs can be recomposed without a
TTS installation:

```bash
PYTHONPATH=src python -m korean_benchmark.audio.compose \
  --rounds-dir examples/audio/rounds \
  --output-dir generated
```

## Evaluate

Run the WAVs through a full-duplex model and save `conversation_id`,
`response_text`, `user_timestamps`, and `ai_timestamps` as JSONL. Timestamps use
16 samples per millisecond. `examples/runtime_results.jsonl` shows the format.

```bash
PYTHONPATH=src python -m korean_benchmark.benchmark.run_core_fdbench_metrics_ko \
  --input-data examples/runtime_results.jsonl \
  --ground-truth examples/reference.jsonl \
  --model-name example \
  --output-dir outputs \
  --log-file outputs/evaluation.log
```

This evaluation code is adapted from
[FD-Bench](https://github.com/pengyizhou/FD-Bench) and includes Korean text
scoring, JSONL input support, and conversation ID binding.

## License

FD-Bench-derived files remain under `LICENSE.txt`. Only the files listed in
`LICENSES/README.md` are licensed under Apache 2.0.
