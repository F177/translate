"""End-to-end: transcribe source video -> translate to pt-BR -> synthesize speech."""

import runpy
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

STEPS = ["07_transcribe.py", "08_translate_pt.py", "09_tts_pt.py"]


def main() -> None:
    for step in STEPS:
        print(f"\n=== Running {step} ===")
        runpy.run_path(str(SCRIPTS_DIR / step), run_name="__main__")


if __name__ == "__main__":
    main()
