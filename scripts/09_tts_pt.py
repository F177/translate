"""Synthesize the pt-BR translation with VoxCPM2 and stitch it into one WAV.

Long transcripts are split into sentence-sized chunks because TTS models
produce more reliable output over shorter spans than one giant paragraph.
"""

import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from voxcpm import VoxCPM

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
TRANSCRIPT_PT_PATH = OUTPUT_DIR / "transcript_pt.txt"

MAX_CHUNK_CHARS = 250


def chunk_text(text: str, max_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current.strip())
    return chunks


def main() -> Path:
    if not TRANSCRIPT_PT_PATH.exists():
        raise FileNotFoundError(f"No pt-BR transcript found at {TRANSCRIPT_PT_PATH}. Run 08_translate_pt.py first.")

    text = TRANSCRIPT_PT_PATH.read_text(encoding="utf-8")
    chunks = chunk_text(text, MAX_CHUNK_CHARS)
    print(f"Synthesizing {len(chunks)} chunk(s) of pt-BR speech...")

    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)

    wavs = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"  [{i}/{len(chunks)}] {chunk[:60]}...")
        wav = model.generate(
            text=chunk,
            cfg_value=2.0,
            inference_timesteps=10,
        )
        wavs.append(wav)

    full_wav = np.concatenate(wavs)
    out_path = OUTPUT_DIR / "narration_pt.wav"
    sf.write(out_path, full_wav, model.tts_model.sample_rate)
    print(f"Saved {out_path}")
    return out_path


if __name__ == "__main__":
    main()
