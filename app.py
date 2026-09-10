"""Simple local web UI for the VoxCPM2 pipeline: text-to-speech, voice cloning,
and the video -> transcribe -> translate -> speak pipeline.

Run with: python app.py
"""

import re

import gradio as gr
import numpy as np

from pipeline_lib import (
    DEFAULT_CFG_VALUE,
    DEFAULT_INFERENCE_TIMESTEPS,
    TARGET_LANGUAGE_CHOICES,
    VOICE_PRESETS,
    chunk_text,
    get_tts_model,
    get_whisper_model,
    list_projects,
    load_project,
    render_voice_previews,
    save_project,
    synthesize_voiced_segments,
    transcribe_to_segments,
    translate_text,
)


def text_to_speech(text: str, voice_description: str):
    if not text.strip():
        raise gr.Error("Enter some text first.")

    full_text = f"({voice_description.strip()}){text.strip()}" if voice_description.strip() else text.strip()
    model = get_tts_model()
    wav = model.generate(text=full_text, cfg_value=DEFAULT_CFG_VALUE, inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS)
    return model.tts_model.sample_rate, wav


def clone_voice(reference_audio: str, reference_transcript: str, text: str):
    if not text.strip():
        raise gr.Error("Enter target text first.")
    if not reference_audio:
        raise gr.Error("Upload or record a reference clip first.")

    model = get_tts_model()
    if reference_transcript.strip():
        wav = model.generate(
            text=text.strip(),
            prompt_wav_path=reference_audio,
            prompt_text=reference_transcript.strip(),
            cfg_value=DEFAULT_CFG_VALUE,
            inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS,
        )
    else:
        wav = model.generate(
            text=text.strip(),
            reference_wav_path=reference_audio,
            cfg_value=DEFAULT_CFG_VALUE,
            inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS,
        )
    return model.tts_model.sample_rate, wav


def run_video_pipeline_simple(video_path: str, target_lang: str, progress=gr.Progress()):
    """Single flat narrator voice for the whole transcript -- no diarization, no HF token,
    no per-speaker editing. For per-speaker voices/effects, use Manual Voice Assignment."""
    if not video_path:
        raise gr.Error("Upload a video first.")

    progress(0.05, desc="Transcribing...")
    whisper = get_whisper_model()
    segments, info = whisper.transcribe(video_path, beam_size=5, vad_filter=True)
    transcript = " ".join(segment.text.strip() for segment in segments)

    progress(0.4, desc=f"Translating to {target_lang}...")
    translated = translate_text(transcript, info.language, target_lang)

    progress(0.55, desc="Synthesizing speech...")
    model = get_tts_model()
    chunks = chunk_text(translated)
    wavs = []
    for i, chunk in enumerate(chunks):
        progress(0.55 + 0.4 * (i / len(chunks)), desc=f"Synthesizing chunk {i + 1}/{len(chunks)}...")
        wavs.append(model.generate(text=chunk, cfg_value=DEFAULT_CFG_VALUE, inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS))
    full_wav = np.concatenate(wavs)

    progress(1.0, desc="Done")
    return transcript, translated, (model.tts_model.sample_rate, full_wav)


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


# Distinct colors cycled by a hash of the voice string, so different voices are visually
# distinguishable in the Lyrics View; index 0 (light gray) is reserved for narrator/blank.
_VOICE_COLORS = ["#e5e5e5", "#4fc3f7", "#81c784", "#ffb74d", "#e57373", "#ba68c8", "#4dd0e1", "#ff8a65", "#4db6ac"]


def _color_for_voice(voice: str) -> str:
    if not voice:
        return _VOICE_COLORS[0]
    import zlib  # not hash(): str hashing is randomized per-process, would shift colors on restart

    return _VOICE_COLORS[1 + (zlib.crc32(voice.encode()) % (len(_VOICE_COLORS) - 1))]


def build_lyrics_lines(tagged_text: str) -> list[dict]:
    """Parse tagged text into per-visual-line entries (splitting each parsed segment on
    embedded newlines too), each carrying its voice -- for the read-only, colored Lyrics
    View (separate from the plain editable transcript textbox below it)."""
    lines = []
    for seg in parse_tagged_transcript(tagged_text):
        for line in seg["translated_text"].split("\n"):
            line = line.strip()
            if line:
                lines.append({"text": line, "voice": seg["voice"]})
    return lines


def build_lyrics_html(tagged_text: str, rows: list[dict]) -> str:
    """Renders the transcript as a scrollable, karaoke-style list: one colored line per
    voice, click-to-seek, and (via the persistent listener set up once by KARAOKE_SYNC_JS)
    the currently-playing line highlights and auto-scrolls into view as the video plays.

    Line-to-timestamp matching is positional against the originally transcribed rows --
    exact as long as line count is unchanged; editing in ways that add/remove whole lines
    desyncs timestamps for every line after the edit (re-transcribing restores it). Lines
    beyond the original row count (or when rows is empty, e.g. after loading a saved
    project) simply get no timestamp: still colored, just not clickable/sync-highlighted.
    """
    lines = build_lyrics_lines(tagged_text)
    if not lines:
        return '<div style="padding:16px;color:#888;">Transcribe a video (or type tagged text below) to see it here.</div>'

    parts = []
    for i, line in enumerate(lines):
        color = _color_for_voice(line["voice"])
        text = (
            line["text"]
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )
        start = rows[i]["start"] if i < len(rows) else None
        end = rows[i]["end"] if i < len(rows) else None
        if start is not None and end is not None:
            data_attrs = f'data-start="{start}" data-end="{end}"'
            onclick = f"var v=document.querySelector('#manual_video_player video');if(v){{v.currentTime={start};}}"
        else:
            data_attrs, onclick = "", ""
        parts.append(f'<div class="lyric-line" {data_attrs} onclick="{onclick}" style="color:{color};">{text}</div>')

    return (
        '<div id="lyrics-container" style="max-height:480px;overflow-y:auto;font-size:17px;'
        'line-height:2;padding:16px;background:#111;border-radius:8px;">' + "".join(parts) + "</div>"
        "<style>.lyric-line{padding:3px 10px;border-radius:4px;cursor:pointer;transition:background 0.15s;}"
        ".lyric-line:hover{background:rgba(255,255,255,0.08);}"
        ".lyric-line.active{background:rgba(255,255,255,0.18);font-weight:600;}</style>"
    )


# Persistent (survives Lyrics View re-renders) karaoke-style highlighting: polls for the
# manual-tab video element (idempotent via a flag, so re-attaching after a new upload
# replaces the element is harmless) and, once found, highlights + auto-scrolls whichever
# .lyric-line's [data-start, data-end) contains the current playback time.
KARAOKE_SYNC_JS = """
() => {
    function setup() {
        const video = document.querySelector('#manual_video_player video');
        if (!video || video.__karaokeAttached) return;
        video.__karaokeAttached = true;
        video.addEventListener('timeupdate', () => {
            const t = video.currentTime;
            document.querySelectorAll('.lyric-line').forEach((el) => {
                const start = parseFloat(el.dataset.start);
                const end = parseFloat(el.dataset.end);
                if (!isNaN(start) && !isNaN(end) && t >= start && t < end) {
                    if (!el.classList.contains('active')) {
                        el.classList.add('active');
                        el.scrollIntoView({block: 'center', behavior: 'smooth'});
                    }
                } else {
                    el.classList.remove('active');
                }
            });
        });
    }
    setInterval(setup, 1000);
}
"""


def insert_tag_js(tag: str) -> str:
    """A button wired to this (via .click(None, js=...)) inserts "[tag] " at the current
    cursor position in the translated-transcript textarea and dispatches a real 'input'
    event so Gradio picks up the change -- an easier way to assign a voice/effect than
    typing brackets by hand. Properly registered via Gradio's own click event (not
    innerHTML-injected), so unlike a <script> tag this reliably executes."""
    return f"""
    () => {{
        const ta = document.querySelector('#manual_transcript_editor textarea');
        if (!ta) return;
        const start = ta.selectionStart ?? ta.value.length;
        const end = ta.selectionEnd ?? ta.value.length;
        const insert = '[{tag}] ';
        ta.value = ta.value.slice(0, start) + insert + ta.value.slice(end);
        const newPos = start + insert.length;
        ta.dispatchEvent(new Event('input', {{bubbles: true}}));
        ta.focus();
        ta.selectionStart = ta.selectionEnd = newPos;
    }}
    """


def manual_transcribe(video_path: str, target_lang: str, auto_detect_speakers: bool, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("Upload a video first.")
    try:
        language, rows = transcribe_to_segments(
            video_path,
            target_lang=target_lang,
            auto_detect_speakers=auto_detect_speakers,
            progress_cb=lambda frac, desc: progress(frac, desc=desc),
        )
    except RuntimeError as e:
        raise gr.Error(str(e))
    tagged_text = rows_to_tagged_text(rows)
    original_text = rows_to_original_text(rows)
    timing_table = rows_to_timing_table(rows)
    return tagged_text, language, rows, build_lyrics_html(tagged_text, rows), original_text, timing_table


def toggle_edit_mode(is_editing: bool, tagged_text: str, rows: list[dict]):
    """Single toggle button, alternating the Lyrics View and the plain editable textbox
    in the same spot -- never a second always-visible box. Explicit state (not a blur/
    click-away trigger, which turned out not to fire reliably) so the button always does
    what its own label says: "Edit" -> switch to typing; "Done" -> refresh the Lyrics
    View from what was typed and switch back to viewing it."""
    if is_editing:
        lyrics_html = build_lyrics_html(tagged_text, rows)
        return (
            gr.update(value=lyrics_html, visible=True),
            gr.update(visible=False),
            False,
            gr.update(value="Edit"),
        )
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        True,
        gr.update(value="Done"),
    )


def rows_to_timing_table(rows: list[dict]) -> list[list]:
    return [[r["start"], r["end"], (r.get("text") or "").strip()] for r in rows]


def apply_timing_ui(timing_table, rows: list[dict], tagged_text: str):
    """Applies hand-adjusted Start/End values (e.g. if auto-detected timing was off) back
    onto the stored rows by position, then refreshes the Lyrics View so karaoke-sync and
    click-to-seek use the corrected timestamps -- text/voice/effect are untouched here."""
    if not rows:
        raise gr.Error("Transcribe the video first.")
    edited = timing_table.values.tolist() if hasattr(timing_table, "values") else [list(r) for r in timing_table]
    updated_rows = []
    for i, r in enumerate(rows):
        if i < len(edited):
            new_row = dict(r)
            try:
                new_row["start"] = float(edited[i][0])
                new_row["end"] = float(edited[i][1])
            except (TypeError, ValueError):
                pass
            updated_rows.append(new_row)
        else:
            updated_rows.append(r)
    return updated_rows, build_lyrics_html(tagged_text, updated_rows)


def preview_voices(progress=gr.Progress()):
    progress(0, desc="Rendering voice previews...")
    previews = render_voice_previews()
    progress(1.0, desc="Done")
    return [previews[key] for key in VOICE_PRESETS]


def manual_synthesize(tagged_text: str, language: str, draft_mode: bool, progress=gr.Progress()):
    if not language:
        raise gr.Error("Transcribe the video first.")
    segments = parse_tagged_transcript(tagged_text)
    if not segments:
        raise gr.Error("No text to synthesize.")

    try:
        return synthesize_voiced_segments(
            segments,
            language,
            progress_cb=lambda frac, desc: progress(frac, desc=desc),
            draft_mode=draft_mode,
        )
    except RuntimeError as e:
        raise gr.Error(str(e))


def save_project_ui(project_name: str, tagged_text: str, original_text: str, language: str):
    if not project_name.strip():
        raise gr.Error("Enter a project name first.")
    if not language:
        raise gr.Error("Transcribe the video first.")
    if not tagged_text.strip():
        raise gr.Error("Nothing to save -- the transcript is empty.")
    path = save_project(project_name.strip(), language, tagged_text, original_text)
    return f"Saved to {path}", gr.update(choices=list_projects())


def load_project_ui(project_name: str):
    if not project_name:
        raise gr.Error("Pick a saved project first.")
    language, tagged_text, original_text = load_project(project_name)
    # Saved projects don't carry timestamps (see save_project's docstring), so the Lyrics
    # View still colors/displays every line, just without click-to-seek or karaoke sync.
    return tagged_text, language, [], build_lyrics_html(tagged_text, []), original_text, []


def refresh_projects():
    return gr.update(choices=list_projects())


with gr.Blocks(title="VoxCPM2 Local TTS") as demo:
    with gr.Tab("Voice Assignment"):
        with gr.Row():
            with gr.Column(scale=3):
                manual_video = gr.Video(label=None, show_label=False, sources=["upload"], elem_id="manual_video_player")
                with gr.Row():
                    manual_target_lang = gr.Dropdown(
                        label="Language", choices=TARGET_LANGUAGE_CHOICES, value="pt",
                        allow_custom_value=True, scale=2,
                    )
                    manual_auto_detect = gr.Checkbox(label="Auto-detect speakers", value=True, scale=1)
                manual_transcribe_button = gr.Button("Transcribe", variant="primary")
            with gr.Column(scale=5):
                with gr.Row():
                    gr.Markdown("**Lyrics View** (click Edit to type, Done to see it colored again)")
                    manual_edit_toggle_button = gr.Button("Edit", size="sm", scale=0)
                manual_is_editing = gr.State(False)
                manual_lyrics_view = gr.HTML(
                    '<div style="padding:16px;color:#888;">Transcribe a video to see it here.</div>'
                )
                manual_transcript_editor = gr.Textbox(
                    show_label=False,
                    elem_id="manual_transcript_editor",
                    visible=False,
                    placeholder=(
                        "Transcribe a video, or type/paste directly, e.g.:\n"
                        "[voice1] Here we go!\n[voice2] Got it!"
                    ),
                    lines=6,
                    max_lines=30,
                )
                manual_original_transcript = gr.Textbox(
                    label="Original (for reference)", lines=6, max_lines=30,
                    placeholder="Original-language transcript appears here after Transcribe.",
                )

        manual_language = gr.State("")
        manual_rows_state = gr.State([])

        with gr.Row():
            manual_draft_mode = gr.Checkbox(label="Draft (fast)", value=True, scale=1)
            manual_synthesize_button = gr.Button("Synthesize", variant="primary", scale=3)
        manual_audio = gr.Audio(label="Narration", type="numpy")

        with gr.Accordion("Voices / tags -- listen, then click Insert to place a tag at your cursor", open=False):
            gr.Markdown(
                "Transcribe pre-fills the transcript with `[voiceN]` tags from automatic speaker "
                "detection -- review it as a draft, not a final answer. The **Lyrics View** above "
                "highlights and auto-scrolls in sync with the video as it plays; click a line to "
                "jump there. Click into the transcript where a voice should change, then click that "
                "voice's **Insert** button below -- no need to type brackets by hand. A tag applies "
                "to all text until the next one."
            )
            manual_preview_button = gr.Button("Preview 8 Voices")
            manual_insert_narrator_button = gr.Button("Insert [narrator] (reset to default voice)")
            manual_insert_narrator_button.click(None, inputs=[], outputs=[], js=insert_tag_js("narrator"))

            manual_voice_previews = []
            for _voice_key in VOICE_PRESETS:
                with gr.Row():
                    manual_voice_previews.append(gr.Audio(label=_voice_key, type="numpy", scale=4))
                    _insert_btn = gr.Button(f"Insert [{_voice_key}]", scale=1)
                    _insert_btn.click(None, inputs=[], outputs=[], js=insert_tag_js(_voice_key))

        with gr.Accordion("Project (save/reload to reuse in another language)", open=False):
            with gr.Row():
                manual_project_name = gr.Textbox(label="Name", placeholder="e.g. bodycam_case_1", scale=2)
                manual_save_button = gr.Button("Save", scale=1)
            manual_save_status = gr.Textbox(label="", interactive=False, show_label=False)
            with gr.Row():
                manual_project_picker = gr.Dropdown(label="Saved projects", choices=list_projects(), scale=2)
                manual_refresh_button = gr.Button("Refresh", scale=1)
                manual_load_button = gr.Button("Load", scale=1)

        with gr.Accordion("Adjust timing (fix start/end seconds if auto-detection got it wrong)", open=False):
            manual_timing_table = gr.Dataframe(
                headers=["Start", "End", "Text"],
                datatype=["number", "number", "str"],
                interactive=True,
                wrap=True,
                label="Edit Start/End, then click Apply Timing. Text is shown for reference only.",
            )
            manual_apply_timing_button = gr.Button("Apply Timing")

        with gr.Accordion("Details (annotated transcript / raw translation)", open=False):
            manual_annotated = gr.Textbox(label="Annotated transcript", lines=6)
            manual_translation = gr.Textbox(label="Translation", lines=6)

        manual_preview_button.click(preview_voices, inputs=[], outputs=manual_voice_previews)
        manual_transcribe_button.click(
            manual_transcribe,
            inputs=[manual_video, manual_target_lang, manual_auto_detect],
            outputs=[
                manual_transcript_editor,
                manual_language,
                manual_rows_state,
                manual_lyrics_view,
                manual_original_transcript,
                manual_timing_table,
            ],
        )
        manual_edit_toggle_button.click(
            toggle_edit_mode,
            inputs=[manual_is_editing, manual_transcript_editor, manual_rows_state],
            outputs=[manual_lyrics_view, manual_transcript_editor, manual_is_editing, manual_edit_toggle_button],
        )
        manual_apply_timing_button.click(
            apply_timing_ui,
            inputs=[manual_timing_table, manual_rows_state, manual_transcript_editor],
            outputs=[manual_rows_state, manual_lyrics_view],
        )
        manual_synthesize_button.click(
            manual_synthesize,
            inputs=[manual_transcript_editor, manual_language, manual_draft_mode],
            outputs=[manual_annotated, manual_translation, manual_audio],
        )
        manual_save_button.click(
            save_project_ui,
            inputs=[manual_project_name, manual_transcript_editor, manual_original_transcript, manual_language],
            outputs=[manual_save_status, manual_project_picker],
        )
        manual_refresh_button.click(refresh_projects, inputs=[], outputs=[manual_project_picker])
        manual_load_button.click(
            load_project_ui,
            inputs=[manual_project_picker],
            outputs=[
                manual_transcript_editor,
                manual_language,
                manual_rows_state,
                manual_lyrics_view,
                manual_original_transcript,
                manual_timing_table,
            ],
        )

    with gr.Tab("Quick Dub (single voice)"):
        gr.Markdown(
            "Fast path: transcribes, translates, and narrates a whole video in one flat narrator "
            "voice. No HF token, no per-speaker control. For multiple voices/effects, use "
            "**Voice Assignment** instead."
        )
        pipeline_video = gr.Video(label="Source video", sources=["upload"])
        pipeline_target_lang = gr.Dropdown(
            label="Target language", choices=TARGET_LANGUAGE_CHOICES, value="pt", allow_custom_value=True
        )
        pipeline_button = gr.Button("Run", variant="primary")
        pipeline_audio = gr.Audio(label="Narration", type="numpy")
        with gr.Accordion("Transcript / translation", open=False):
            pipeline_transcript = gr.Textbox(label="Transcript (original language)", lines=6)
            pipeline_translation = gr.Textbox(label="Translation", lines=6)
        pipeline_button.click(
            run_video_pipeline_simple,
            inputs=[pipeline_video, pipeline_target_lang],
            outputs=[pipeline_transcript, pipeline_translation, pipeline_audio],
        )

    with gr.Tab("Text to Speech"):
        tts_text = gr.Textbox(label="Text", lines=4, placeholder="Type what you want spoken...")
        tts_voice_desc = gr.Textbox(
            label="Voice description (optional)",
            placeholder="e.g. A young woman, gentle and sweet voice",
        )
        tts_button = gr.Button("Generate", variant="primary")
        tts_audio = gr.Audio(label="Output", type="numpy")
        tts_button.click(text_to_speech, inputs=[tts_text, tts_voice_desc], outputs=tts_audio)

    with gr.Tab("Voice Cloning"):
        clone_reference = gr.Audio(label="Reference clip (5-15s of clean speech)", type="filepath")
        clone_transcript = gr.Textbox(
            label="Reference transcript (optional, improves fidelity)",
            placeholder="Exact words spoken in the reference clip...",
        )
        clone_text = gr.Textbox(label="Text to speak in the cloned voice", lines=4)
        clone_button = gr.Button("Generate", variant="primary")
        clone_audio = gr.Audio(label="Output", type="numpy")
        clone_button.click(
            clone_voice,
            inputs=[clone_reference, clone_transcript, clone_text],
            outputs=clone_audio,
        )

    demo.load(None, inputs=[], outputs=[], js=KARAOKE_SYNC_JS)


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="violet", neutral_hue="slate"))
