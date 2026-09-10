"""Inline-tag transcript parsing/serialization, ported verbatim from the retired Gradio
UI's app.py (already tested there: 12 cases covering basic tags, resets, combined tags,
custom descriptions, case-insensitivity, malformed brackets, and round-tripping).

The frontend's src/tags.ts is an independent TypeScript port of the same logic used only
for instant client-side preview/coloring -- this module is the authoritative parser that
actually determines what gets synthesized. The two only need to agree on tag syntax, not
share code.
"""

import re

from pipeline_lib import VOICE_PRESETS

TAG_RE = re.compile(r"\[([^\[\]]+)\]")


def rows_to_tagged_text(rows: list[dict]) -> str:
    """Serialize transcript rows into an editable string with inline voice tags, e.g.
    "[voice1] hello there [narrator] and so on". A tag applies to all following text
    until the next tag, so consecutive rows sharing the same voice don't get re-tagged --
    only actual changes are marked, keeping the draft readable."""
    lines = []
    last_voice = ""
    for r in rows:
        text = (r.get("translated_text") or r.get("text") or "").strip()
        if not text:
            continue
        voice = (r.get("voice") or "").strip()
        prefix = f"[{voice if voice else 'narrator'}] " if voice != last_voice else ""
        lines.append(f"{prefix}{text}")
        last_voice = voice
    return "\n".join(lines)


def rows_to_original_text(rows: list[dict]) -> str:
    """Plain original-language transcript, one row per line in the same order/skip-rule
    as rows_to_tagged_text, so the two line up for side-by-side review."""
    lines = []
    for r in rows:
        if not (r.get("translated_text") or r.get("text") or "").strip():
            continue
        lines.append((r.get("text") or "").strip())
    return "\n".join(lines)


def rows_to_timing_table(rows: list[dict]) -> list[list]:
    return [[r["start"], r["end"], (r.get("text") or "").strip()] for r in rows]


def parse_tagged_transcript(text: str) -> list[dict]:
    """Parse an inline-tagged transcript back into segments: {"translated_text", "voice"}.
    A [tag] sets the voice for all text after it, until the next tag; text before the
    first tag uses the default narrator voice.

    Recognized tag keywords (case-insensitive):
      - voice1..voice8   : a preset voice (see VOICE_PRESETS)
      - narrator / none  : reset to the default narrator voice
      - anything else    : treated as a raw custom voice-design description
    """
    segments = []
    current_voice = ""
    pos = 0
    for m in TAG_RE.finditer(text):
        chunk = text[pos : m.start()].strip()
        if chunk:
            segments.append({"translated_text": chunk, "voice": current_voice})
        part = m.group(1).strip()
        key = part.lower()
        if key in ("narrator", "none", ""):
            current_voice = ""
        elif key in VOICE_PRESETS:
            current_voice = key
        else:
            current_voice = part
        pos = m.end()

    tail = text[pos:].strip()
    if tail:
        segments.append({"translated_text": tail, "voice": current_voice})
    return segments
