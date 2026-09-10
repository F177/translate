"""Translate output/transcript.txt into Brazilian Portuguese using Argos Translate
(fully offline, downloads a translation model package the first time it runs).
"""

from pathlib import Path

import argostranslate.package
import argostranslate.translate

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
TRANSCRIPT_PATH = OUTPUT_DIR / "transcript.txt"

SOURCE_LANG = "en"
TARGET_LANG = "pt"


def ensure_package_installed(from_code: str, to_code: str) -> None:
    installed = {(p.from_code, p.to_code) for p in argostranslate.package.get_installed_packages()}
    if (from_code, to_code) in installed:
        return

    print(f"Downloading Argos Translate package: {from_code} -> {to_code}...")
    argostranslate.package.update_package_index()
    available = argostranslate.package.get_available_packages()
    package = next(p for p in available if p.from_code == from_code and p.to_code == to_code)
    argostranslate.package.install_from_path(package.download())


def main() -> Path:
    if not TRANSCRIPT_PATH.exists():
        raise FileNotFoundError(f"No transcript found at {TRANSCRIPT_PATH}. Run 07_transcribe.py first.")

    ensure_package_installed(SOURCE_LANG, TARGET_LANG)

    transcript = TRANSCRIPT_PATH.read_text(encoding="utf-8")
    translated = argostranslate.translate.translate(transcript, SOURCE_LANG, TARGET_LANG)

    out_path = OUTPUT_DIR / "transcript_pt.txt"
    out_path.write_text(translated, encoding="utf-8")
    print(f"Saved pt-BR translation ({len(translated)} chars) to {out_path}")
    return out_path


if __name__ == "__main__":
    main()
