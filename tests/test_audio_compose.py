# Tests FD-Bench-derived behavior; licensed under LICENSE.txt.

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

from korean_benchmark.audio.compose import SAMPLE_RATE, compose_conversation, write_pcm16_mono


class AudioComposeTest(unittest.TestCase):
    def test_rounds_and_timestamps_are_aligned(self) -> None:
        record = {
            "round-1": {"user": "첫 발화", "interruption": "Further Inquiry"},
            "round-2": {"user": "둘째 발화", "interruption": "None"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "round_1.wav", root / "round_2.wav"]
            write_pcm16_mono(paths[0], b"\x01\x00" * SAMPLE_RATE)
            write_pcm16_mono(paths[1], b"\x02\x00" * (SAMPLE_RATE // 2))

            frames, timestamps = compose_conversation(record, paths, "easy", 13)
            output = root / "conversation.wav"
            write_pcm16_mono(output, frames)

            self.assertEqual(timestamps[0], {"start": 0, "end": 16000})
            self.assertGreater(timestamps[1]["start"], timestamps[0]["end"])
            self.assertEqual(timestamps[1]["end"] - timestamps[1]["start"], 8000)
            with wave.open(str(output), "rb") as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (24000, 1, 2))
                self.assertEqual(round(wav.getnframes() * 16000 / 24000), timestamps[-1]["end"])


if __name__ == "__main__":
    unittest.main()
