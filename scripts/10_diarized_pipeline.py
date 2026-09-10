"""End-to-end: transcribe -> diarize speakers -> translate to pt -> synthesize,
giving non-narrator speakers (quoted people, radio chatter, etc.) a distinct voice
from the narrator. Requires HF_TOKEN in a .env file at the project root (see README).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soundfile as sf

from pipeline_lib import run_diarized_pipeline

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "source"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def find_source_video() -> Path:
    candidates = sorted(p for p in SOURCE_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    if not candidates:
        raise FileNotFoundError(f"No video file found in {SOURCE_DIR}")
    return candidates[0]


def main() -> None:
    video_path = find_source_video()
    print(f"Running diarized pipeline on {video_path.name}...")

    def report(fraction: float, desc: str) -> None:
        print(f"  [{fraction * 100:5.1f}%] {desc}")

    annotated_transcript, translated, (sample_rate, wav) = run_diarized_pipeline(
        str(video_path), progress_cb=report
    )

    (OUTPUT_DIR / "transcript_annotated.txt").write_text(annotated_transcript, encoding="utf-8")
    (OUTPUT_DIR / "transcript_pt_multivoice.txt").write_text(translated, encoding="utf-8")
    out_path = OUTPUT_DIR / "narration_pt_multivoice.wav"
    sf.write(out_path, wav, sample_rate)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
