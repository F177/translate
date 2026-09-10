"""Transcribe the video in source/ using faster-whisper (local, offline STT)."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "source"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

if sys.platform == "win32":
    # ctranslate2's CUDA backend lazy-loads cuBLAS/cuDNN via a search that only
    # honors PATH (add_dll_directory alone isn't enough), so point it at torch's
    # bundled copies of those DLLs instead of requiring a separate CUDA Toolkit install.
    torch_lib_dir = Path(sys.exec_prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if torch_lib_dir.is_dir():
        os.environ["PATH"] = str(torch_lib_dir) + os.pathsep + os.environ.get("PATH", "")
        os.add_dll_directory(str(torch_lib_dir))

from faster_whisper import WhisperModel

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}

# "small" runs reasonably fast on CPU; bump to "medium" or "large-v3" for
# better accuracy if you have a GPU (compute_type="float16").
MODEL_SIZE = "small"


def find_source_video() -> Path:
    candidates = sorted(p for p in SOURCE_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    if not candidates:
        raise FileNotFoundError(f"No video file found in {SOURCE_DIR}")
    return candidates[0]


def main() -> Path:
    video_path = find_source_video()
    print(f"Transcribing {video_path.name} with faster-whisper ({MODEL_SIZE})...")

    model = WhisperModel(MODEL_SIZE, device="auto", compute_type="int8")
    segments, info = model.transcribe(str(video_path), beam_size=5)

    print(f"Detected language: {info.language} (p={info.language_probability:.2f})")

    text_parts = [segment.text.strip() for segment in segments]
    transcript = " ".join(text_parts)

    out_path = OUTPUT_DIR / "transcript.txt"
    out_path.write_text(transcript, encoding="utf-8")
    print(f"Saved transcript ({len(transcript)} chars) to {out_path}")
    return out_path


if __name__ == "__main__":
    main()
