"""FastAPI backend for the VoxCPM2 local dubbing pipeline (replaces the Gradio UI).

Run from the project root with:
    .venv\\Scripts\\python.exe -m uvicorn backend.main:app --port 8000

pipeline_lib.py is untouched pure business logic; this module is purely HTTP glue,
covering the same functionality app.py (Gradio) used to.
"""

import shutil
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import tasks
from backend.tagging import (
    parse_tagged_transcript,
    rows_to_original_text,
    rows_to_tagged_text,
    rows_to_timing_table,
)
from pipeline_lib import (
    DEFAULT_CFG_VALUE,
    DEFAULT_INFERENCE_TIMESTEPS,
    TARGET_LANGUAGE_CHOICES,
    VOICE_PRESETS,
    chunk_text,
    delete_custom_voice,
    generate_voice_sample,
    get_tts_model,
    get_whisper_model,
    list_projects,
    load_custom_voices,
    load_project,
    render_voice_previews,
    save_custom_voice,
    save_project,
    synthesize_voiced_segments,
    transcribe_to_segments,
    translate_text,
)

ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = ROOT / "output" / "uploads"
AUDIO_DIR = ROOT / "output" / "generated_audio"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VoxCPM2 Local Dubbing API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def _save_audio(sample_rate: int, wav: np.ndarray) -> str:
    audio_id = f"{uuid.uuid4()}.wav"
    sf.write(AUDIO_DIR / audio_id, wav, sample_rate)
    return f"/api/audio/{audio_id}"


@app.get("/api/config")
def get_config():
    return {
        "voicePresets": list(VOICE_PRESETS.keys()),
        "targetLanguages": TARGET_LANGUAGE_CHOICES,
    }


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    ext = Path(file.filename or "video.mp4").suffix or ".mp4"
    video_id = f"{uuid.uuid4()}{ext}"
    dest = UPLOADS_DIR / video_id
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"videoId": video_id, "url": f"/api/video/{video_id}"}


@app.get("/api/video/{video_id}")
def get_video(video_id: str):
    path = UPLOADS_DIR / video_id
    if not path.exists():
        raise HTTPException(404, "Video not found")
    return FileResponse(path)


@app.get("/api/audio/{audio_id}")
def get_audio(audio_id: str):
    path = AUDIO_DIR / audio_id
    if not path.exists():
        raise HTTPException(404, "Audio not found")
    return FileResponse(path)


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str):
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(404, "Task not found")
    return task


class TranscribeRequest(BaseModel):
    videoId: str
    targetLang: str = "pt"
    autoDetectSpeakers: bool = True


@app.post("/api/transcribe")
def transcribe(req: TranscribeRequest):
    video_path = UPLOADS_DIR / req.videoId
    if not video_path.exists():
        raise HTTPException(404, "Video not found")

    def work(progress_cb):
        language, rows = transcribe_to_segments(
            str(video_path),
            target_lang=req.targetLang,
            auto_detect_speakers=req.autoDetectSpeakers,
            progress_cb=progress_cb,
        )
        return {
            "language": language,
            "rows": rows,
            "taggedText": rows_to_tagged_text(rows),
            "originalText": rows_to_original_text(rows),
            "timingTable": rows_to_timing_table(rows),
        }

    return {"taskId": tasks.submit(work)}


@app.post("/api/voice-previews")
def voice_previews():
    def work(progress_cb):
        previews = render_voice_previews()
        return {key: _save_audio(sr, wav) for key, (sr, wav) in previews.items()}

    return {"taskId": tasks.submit(work)}


def _voices_list():
    return [{"key": key, **entry} for key, entry in sorted(load_custom_voices().items())]


@app.get("/api/voices")
def get_voices():
    return {"voices": _voices_list()}


class SaveVoiceRequest(BaseModel):
    name: str
    description: str


@app.post("/api/voices")
def create_voice(req: SaveVoiceRequest):
    try:
        key = save_custom_voice(req.name, req.description)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    return {"key": key, "voices": _voices_list()}


@app.delete("/api/voices/{key}")
def remove_voice(key: str):
    delete_custom_voice(key)
    return {"voices": _voices_list()}


class VoiceSampleRequest(BaseModel):
    description: str
    text: str = ""


@app.post("/api/voice-sample")
def voice_sample(req: VoiceSampleRequest):
    if not req.description.strip():
        raise HTTPException(400, "Enter a voice description first.")

    def work(progress_cb):
        sr, wav = generate_voice_sample(req.description, req.text or "")
        return {"audioUrl": _save_audio(sr, wav)}

    return {"taskId": tasks.submit(work)}


class SynthesizeLine(BaseModel):
    start: float
    end: float
    text: str


class SynthesizeRequest(BaseModel):
    lines: list[SynthesizeLine]
    language: str
    draftMode: bool = True
    videoId: str | None = None
    keepBackground: bool = True


@app.post("/api/synthesize")
def synthesize(req: SynthesizeRequest):
    # Parsed per-line (not by joining into one string first) so each segment keeps its
    # own line's start/end for timeline placement -- joining would lose that alignment
    # whenever consecutive lines share a voice and so have no tag between them.
    segments = []
    for line in req.lines:
        parsed = parse_tagged_transcript(line.text)
        if not parsed:
            continue
        segment = parsed[0]
        segment["start"] = line.start
        segment["end"] = line.end
        segments.append(segment)
    if not segments:
        raise HTTPException(400, "No text to synthesize.")

    video_path = str(UPLOADS_DIR / req.videoId) if req.videoId else None

    def work(progress_cb):
        annotated, translated, (sr, wav) = synthesize_voiced_segments(
            segments,
            req.language,
            progress_cb=progress_cb,
            draft_mode=req.draftMode,
            video_path=video_path,
            keep_background=req.keepBackground and video_path is not None,
        )
        return {"annotated": annotated, "translated": translated, "audioUrl": _save_audio(sr, wav)}

    return {"taskId": tasks.submit(work)}


@app.get("/api/projects")
def get_projects():
    return {"projects": list_projects()}


class SaveProjectRequest(BaseModel):
    name: str
    language: str
    taggedText: str
    originalText: str = ""


@app.post("/api/projects")
def create_project(req: SaveProjectRequest):
    if not req.name.strip():
        raise HTTPException(400, "Enter a project name.")
    if not req.taggedText.strip():
        raise HTTPException(400, "Nothing to save -- the transcript is empty.")
    path = save_project(req.name.strip(), req.language, req.taggedText, req.originalText)
    return {"path": str(path), "projects": list_projects()}


@app.get("/api/projects/{name}")
def get_project(name: str):
    try:
        language, tagged_text, original_text = load_project(name)
    except RuntimeError as e:
        raise HTTPException(404, str(e))
    return {"language": language, "taggedText": tagged_text, "originalText": original_text}


class QuickDubRequest(BaseModel):
    videoId: str
    targetLang: str = "pt"


@app.post("/api/quick-dub")
def quick_dub(req: QuickDubRequest):
    video_path = UPLOADS_DIR / req.videoId
    if not video_path.exists():
        raise HTTPException(404, "Video not found")

    def work(progress_cb):
        progress_cb(0.05, "Transcribing...")
        whisper = get_whisper_model()
        segments, info = whisper.transcribe(str(video_path), beam_size=5, vad_filter=True)
        transcript = " ".join(s.text.strip() for s in segments)

        progress_cb(0.4, f"Translating to {req.targetLang}...")
        translated = translate_text(transcript, info.language, req.targetLang)

        progress_cb(0.55, "Synthesizing speech...")
        model = get_tts_model()
        chunks = chunk_text(translated)
        wavs = []
        for i, chunk in enumerate(chunks):
            progress_cb(0.55 + 0.4 * (i / len(chunks)), f"Synthesizing chunk {i + 1}/{len(chunks)}...")
            wavs.append(
                model.generate(text=chunk, cfg_value=DEFAULT_CFG_VALUE, inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS)
            )
        full_wav = np.concatenate(wavs)
        progress_cb(1.0, "Done")
        return {
            "transcript": transcript,
            "translated": translated,
            "audioUrl": _save_audio(model.tts_model.sample_rate, full_wav),
        }

    return {"taskId": tasks.submit(work)}


class TextToSpeechRequest(BaseModel):
    text: str
    voiceDescription: str = ""


@app.post("/api/tts")
def text_to_speech(req: TextToSpeechRequest):
    if not req.text.strip():
        raise HTTPException(400, "Enter some text.")
    full_text = f"({req.voiceDescription.strip()}){req.text.strip()}" if req.voiceDescription.strip() else req.text.strip()

    def work(progress_cb):
        model = get_tts_model()
        wav = model.generate(text=full_text, cfg_value=DEFAULT_CFG_VALUE, inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS)
        return {"audioUrl": _save_audio(model.tts_model.sample_rate, wav)}

    return {"taskId": tasks.submit(work)}


@app.post("/api/voice-clone")
async def voice_clone(
    text: str = Form(...),
    referenceTranscript: str = Form(""),
    referenceAudio: UploadFile = File(...),
):
    if not text.strip():
        raise HTTPException(400, "Enter target text.")
    ref_id = f"{uuid.uuid4()}_{referenceAudio.filename or 'ref.wav'}"
    ref_path = UPLOADS_DIR / ref_id
    with ref_path.open("wb") as f:
        shutil.copyfileobj(referenceAudio.file, f)

    def work(progress_cb):
        model = get_tts_model()
        if referenceTranscript.strip():
            wav = model.generate(
                text=text.strip(),
                prompt_wav_path=str(ref_path),
                prompt_text=referenceTranscript.strip(),
                cfg_value=DEFAULT_CFG_VALUE,
                inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS,
            )
        else:
            wav = model.generate(
                text=text.strip(),
                reference_wav_path=str(ref_path),
                cfg_value=DEFAULT_CFG_VALUE,
                inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS,
            )
        return {"audioUrl": _save_audio(model.tts_model.sample_rate, wav)}

    return {"taskId": tasks.submit(work)}
