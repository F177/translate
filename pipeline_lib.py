"""Shared pipeline logic: local TTS, translation, transcription, and speaker
diarization (narrator vs. other speakers), used by both app.py and the scripts/.

Speaker diarization requires a HuggingFace token with access to the gated
pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0 models. Put it in a
.env file in the project root as:
    HF_TOKEN=hf_xxxxxxxx
"""

import gc
import json
import os
import re
import sys
from pathlib import Path

if sys.platform == "win32":
    # ctranslate2/pyannote's CUDA backends lazy-load cuBLAS/cuDNN via a search that
    # only honors PATH (add_dll_directory alone isn't enough), so point it at torch's
    # bundled copies instead of requiring a separate CUDA Toolkit install.
    _torch_lib_dir = Path(sys.exec_prefix) / "Lib" / "site-packages" / "torch" / "lib"
    if _torch_lib_dir.is_dir():
        os.environ["PATH"] = str(_torch_lib_dir) + os.pathsep + os.environ.get("PATH", "")
        os.add_dll_directory(str(_torch_lib_dir))

import numpy as np
import requests
import torch
from voxcpm import VoxCPM

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "output" / "cache_multivoice"
VOICE_PREVIEW_DIR = ROOT / "output" / "voice_previews"
PROJECTS_DIR = ROOT / "output" / "projects"
CUSTOM_VOICES_PATH = ROOT / "output" / "custom_voices.json"
BACKGROUND_CACHE_DIR = ROOT / "output" / "cache_background"

# facebook/nllb-200-1.3B covers ~200 languages from one local model (vs. Argos
# Translate needing a separately-downloaded, uneven-quality model per language pair), so
# switching a project's target language later doesn't depend on a package existing for
# that specific pair. Sized up from the distilled 600M checkpoint for noticeably more
# natural/fluent output (still CPU-only, so this doesn't touch the GPU's tight VRAM
# budget) -- confirmed via HfApi.list_repo_files that 1.3B also only ships a legacy
# pytorch_model.bin (no native safetensors), same as 600M, so it's converted once to
# safetensors on first use the same way (see _ensure_translation_model_converted): recent
# `transformers` refuses to load a non-safetensors checkpoint directly on torch<2.6.
TRANSLATION_MODEL_NAME = "facebook/nllb-200-1.3B"
TRANSLATION_MODEL_DIR = ROOT / ".cache" / "nllb-200-1.3B-safetensors"

# Common ISO 639-1 codes (what faster-whisper detects) mapped to NLLB's FLORES-200 codes.
# Add more pairs here as needed -- resolve_lang_code() falls back to raising a clear error
# for anything unmapped rather than guessing.
NLLB_LANG_CODES = {
    "en": "eng_Latn", "pt": "por_Latn", "es": "spa_Latn", "fr": "fra_Latn",
    "de": "deu_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang",
    "zh": "zho_Hans", "ru": "rus_Cyrl", "ar": "arb_Arab", "hi": "hin_Deva",
    "nl": "nld_Latn", "pl": "pol_Latn", "tr": "tur_Latn", "vi": "vie_Latn",
    "th": "tha_Thai", "id": "ind_Latn", "sv": "swe_Latn", "da": "dan_Latn",
    "no": "nob_Latn", "fi": "fin_Latn", "el": "ell_Grek", "he": "heb_Hebr",
    "cs": "ces_Latn", "ro": "ron_Latn", "hu": "hun_Latn", "uk": "ukr_Cyrl",
    "bg": "bul_Cyrl", "hr": "hrv_Latn", "sk": "slk_Latn", "ms": "zsm_Latn",
    "fa": "pes_Arab", "ur": "urd_Arab", "bn": "ben_Beng", "ta": "tam_Taml",
    "te": "tel_Telu", "mr": "mar_Deva", "sw": "swh_Latn",
}

# Target-language choices offered in the UI (subset of NLLB_LANG_CODES for a manageable
# dropdown) -- any key in NLLB_LANG_CODES works if you type it elsewhere.
TARGET_LANGUAGE_CHOICES = ["pt", "es", "fr", "de", "it", "ja", "ko", "zh", "ru", "en"]

# cfg_value is left at VoxCPM2's documented default -- lowering it weakens how strongly
# generation follows a voice-design description, which would undercut the whole point of
# per-speaker voices. inference_timesteps is cut from the documented default of 10: this
# is the safe lever, giving a real (~25%) speedup with no impact on voice adherence.
DEFAULT_CFG_VALUE = 2.0
DEFAULT_INFERENCE_TIMESTEPS = 6

# Draft mode: for iterating on the pipeline/UI itself (workflow, tagging, voice
# assignment) rather than judging final audio quality. cfg_value is deliberately left at
# DEFAULT_CFG_VALUE, not lowered: VoxCPM2 has an internal "bad case" retry mechanism
# (generate()'s retry_badcase), and a low cfg_value makes rough-quality output common
# enough to trigger repeated internal retries -- measured this making cfg=1.0 runs
# *slower* overall (up to 2x) despite each individual attempt being cheaper. Only
# inference_timesteps is safe to cut: measured a real, reproducible ~40% speedup
# (~5.0s vs ~8.3s for a short line) with no retry penalty. Never used unless explicitly
# opted into via draft_mode=True.
DRAFT_CFG_VALUE = DEFAULT_CFG_VALUE
DRAFT_INFERENCE_TIMESTEPS = 3

# 8 preset voice-design descriptions, selectable in the UI by key ("voice1".."voice8")
# after previewing them, so quoted people/other speakers can sound distinct from the
# narrator and from each other without having to type a full description each time.
# Written in English to match VoxCPM2's documented voice-design examples, even though
# the spoken text itself will be Portuguese -- the description only steers the voice.
VOICE_PRESETS = {
    "voice1": "(A man speaking urgently over a police radio, tense voice)",
    "voice2": "(A woman, serious and firm voice)",
    "voice3": "(An older man, calm and authoritative voice)",
    "voice4": "(A young man, stressed and anxious voice)",
    "voice5": "(A young woman, gentle and warm voice)",
    "voice6": "(A middle-aged woman, confident and professional voice)",
    "voice7": "(An older woman, wise and measured voice)",
    "voice8": "(A young man, energetic and friendly voice)",
}
VOICE_PREVIEW_TEXT = "Esta e uma amostra desta voz."

# Used for every "narrator"/blank-voice segment. Without ANY voice-design description,
# VoxCPM2 has nothing anchoring it to a consistent voice identity across separate
# generate() calls -- confirmed by measuring per-segment pitch on a real multi-line
# synthesis: median F0 ranged from 94Hz to 309Hz line to line (deep male to
# near-child-like) despite every line being "the same" blank narrator voice. Giving the
# default narrator a fixed description, same as the numbered presets, keeps every
# narrator line's voice identity consistent through a whole video instead of randomly
# resampling a new one per line.
DEFAULT_NARRATOR_VOICE = "(A neutral, clear news narrator voice, calm and steady)"

# Used by the automatic diarization pipeline to cycle non-narrator speakers through
# the same 8 presets.
ALT_VOICE_POOL = list(VOICE_PRESETS.values())

# Seeded the first time the app runs so there's something usable right away; the user can
# add/remove more from the Voice Studio page. Descriptions are in Portuguese since that's
# the language of the content this project dubs into.
DEFAULT_CUSTOM_VOICES = {
    "reporter_tv": {
        "name": "Repórter de TV",
        "description": "Uma mulher jovem, voz clara e enérgica de repórter de telejornal, falando com entusiasmo",
    },
    "delegado_serio": {
        "name": "Delegado Sério",
        "description": "Um homem de meia-idade, voz grave, séria e autoritária de delegado de polícia",
    },
    "vizinha_nervosa": {
        "name": "Vizinha Nervosa",
        "description": "Uma mulher mais velha, voz trêmula e nervosa, falando rápido e preocupada",
    },
}


def _voice_key(name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", name.strip().lower()).strip("_")


def resolve_voice(voice_field: str | None) -> str:
    """Map a UI voice field to an actual voice-design description: a preset key
    ("voice1".."voice8") resolves to its description, a saved custom voice's key
    resolves to its description (wrapped in parens, same convention as the built-in
    presets), blank resolves to DEFAULT_NARRATOR_VOICE (a fixed description, not no
    description at all -- see its docstring for why that matters), and anything else is
    treated as a raw custom description (the caller is responsible for its own
    parens, if any -- this lets a tag fully control the prompt prefix)."""
    value = (voice_field or "").strip()
    if not value:
        return DEFAULT_NARRATOR_VOICE
    key = value.lower()
    if key in VOICE_PRESETS:
        return VOICE_PRESETS[key]
    custom = load_custom_voices()
    if key in custom:
        return f"({custom[key]['description']})"
    return value


def load_custom_voices() -> dict[str, dict[str, str]]:
    """User-designed voice presets: {key: {"name", "description"}}, persisted to disk so
    they survive a server restart and can be reused via [key] tags. Seeded with a few
    Portuguese defaults on first run."""
    if not CUSTOM_VOICES_PATH.exists():
        CUSTOM_VOICES_PATH.parent.mkdir(parents=True, exist_ok=True)
        CUSTOM_VOICES_PATH.write_text(
            json.dumps(DEFAULT_CUSTOM_VOICES, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return dict(DEFAULT_CUSTOM_VOICES)
    return json.loads(CUSTOM_VOICES_PATH.read_text(encoding="utf-8"))


def save_custom_voice(name: str, description: str) -> str:
    """Save (or overwrite, if the slugified name already exists) a user-designed voice
    preset. Returns the key it was saved under, e.g. "[key]" in the tagged editor."""
    name = name.strip()
    description = description.strip()
    if not name:
        raise RuntimeError("Enter a name for this voice.")
    if not description:
        raise RuntimeError("Enter a description for this voice.")
    key = _voice_key(name)
    if not key:
        raise RuntimeError("Enter a name for this voice.")
    if key in VOICE_PRESETS:
        raise RuntimeError(f'"{key}" is a reserved preset name -- choose a different name.')
    voices = load_custom_voices()
    voices[key] = {"name": name, "description": description}
    CUSTOM_VOICES_PATH.write_text(json.dumps(voices, indent=2, ensure_ascii=False), encoding="utf-8")
    return key


def delete_custom_voice(key: str) -> None:
    voices = load_custom_voices()
    voices.pop(key.strip().lower(), None)
    CUSTOM_VOICES_PATH.write_text(json.dumps(voices, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_voice_sample(description: str, text: str = VOICE_PREVIEW_TEXT) -> tuple[int, np.ndarray]:
    """Synthesize a one-off sample for a voice description that may not be saved yet --
    used by the Voice Studio page to preview a voice before committing to a preset."""
    description = description.strip()
    if not description:
        raise RuntimeError("Enter a voice description first.")
    model = get_tts_model()
    wav = model.generate(
        text=f"({description}){text.strip() or VOICE_PREVIEW_TEXT}",
        cfg_value=DEFAULT_CFG_VALUE,
        inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS,
    )
    return model.tts_model.sample_rate, wav


def render_voice_previews() -> dict[str, tuple[int, np.ndarray]]:
    """Synthesize a short sample of every preset voice (the 8 built-ins plus any saved
    custom voices), so the UI can offer an audio preview before assigning voices to
    transcript rows. Every sample is also saved to VOICE_PREVIEW_DIR so it survives a
    page refresh or server restart instead of only existing in that browser session."""
    import soundfile as sf

    model = get_tts_model()
    VOICE_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    all_voices = dict(VOICE_PRESETS)
    for key, entry in load_custom_voices().items():
        all_voices[key] = f"({entry['description']})"

    results = {}
    for key, description in all_voices.items():
        wav = model.generate(
            text=f"{description}{VOICE_PREVIEW_TEXT}",
            cfg_value=DEFAULT_CFG_VALUE,
            inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS,
        )
        sample_rate = model.tts_model.sample_rate
        results[key] = (sample_rate, wav)
        sf.write(VOICE_PREVIEW_DIR / f"{key}.wav", wav, sample_rate)
    return results

_tts_model: VoxCPM | None = None
_whisper_model = None
_diarization_pipeline = None


def get_tts_model() -> VoxCPM:
    global _tts_model
    if _tts_model is None:
        _tts_model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    return _tts_model


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        # float16 (up from int8): better numerical precision, small speed cost -- "small"
        # is light enough that this barely matters for VRAM even alongside VoxCPM2.
        _whisper_model = WhisperModel("small", device="auto", compute_type="float16")
    return _whisper_model


def load_hf_token() -> str:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN not set. Create a .env file in the project root with:\n"
            "HF_TOKEN=hf_xxxxxxxx\n"
            "Get one at https://huggingface.co/settings/tokens after accepting the model "
            "terms at https://huggingface.co/pyannote/speaker-diarization-3.1 and "
            "https://huggingface.co/pyannote/segmentation-3.0"
        )
    return token


def _patch_hf_hub_download_for_legacy_use_auth_token() -> None:
    """pyannote.audio==3.3.2 (needed for its torch/numpy<2 compatibility -- see
    requirements.txt) still calls huggingface_hub.hf_hub_download(use_auth_token=...),
    a parameter newer huggingface_hub versions (pulled in by gradio/transformers) removed
    in favor of `token=`. Patch it before pyannote.audio's submodules bind their own
    `from huggingface_hub import hf_hub_download` reference at import time."""
    import huggingface_hub

    if getattr(huggingface_hub.hf_hub_download, "_patched_for_use_auth_token", False):
        return

    original = huggingface_hub.hf_hub_download

    def patched(*args, **kwargs):
        if "use_auth_token" in kwargs:
            kwargs["token"] = kwargs.pop("use_auth_token")
        return original(*args, **kwargs)

    patched._patched_for_use_auth_token = True
    huggingface_hub.hf_hub_download = patched


def get_diarization_pipeline():
    global _diarization_pipeline
    if _diarization_pipeline is None:
        _patch_hf_hub_download_for_legacy_use_auth_token()
        from pyannote.audio import Pipeline

        token = load_hf_token()
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
        if pipeline is None:
            raise RuntimeError(
                "Failed to load pyannote/speaker-diarization-3.1 (see the warning printed above "
                "this error for the actual cause). Most likely you still need to accept the model "
                "terms for both https://huggingface.co/pyannote/speaker-diarization-3.1 and "
                "https://huggingface.co/pyannote/segmentation-3.0 while logged into the account "
                "that issued your HF_TOKEN."
            )
        _diarization_pipeline = pipeline
        if torch.cuda.is_available():
            _diarization_pipeline.to(torch.device("cuda"))
    return _diarization_pipeline


def _log_vram(label: str) -> None:
    if not torch.cuda.is_available():
        return
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print(f"[VRAM] {label}: {free_bytes / 1e9:.2f} GB free / {total_bytes / 1e9:.2f} GB total")


def release_transcription_models() -> None:
    """Drops the whisper/diarization singletons and frees their CUDA allocations, once
    transcription/diarization work is done and before VoxCPM2 is loaded for synthesis --
    both are GPU-resident and otherwise stay loaded for the rest of the process,
    competing with VoxCPM2 for this project's tight 6GB VRAM budget (see CLAUDE.md).
    Both getters stay lazy, so a later call just reloads on demand.

    Only effective if the caller doesn't also keep a local reference to either model
    alive past its last use (e.g. binding `get_whisper_model()`'s return value to a name,
    or keeping the generator `.transcribe()` returns around after exhausting it) --
    gc.collect() can't free an object something else still points to."""
    global _whisper_model, _diarization_pipeline
    _log_vram("before releasing transcription models")
    _whisper_model = None
    _diarization_pipeline = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _log_vram("after releasing transcription models")


def extract_audio_waveform(path: str, target_sr: int = 16000, layout: str = "mono") -> tuple[torch.Tensor, int]:
    """Decode any audio/video file's audio track to a waveform tensor via PyAV, avoiding
    a dependency on a separately installed ffmpeg CLI binary. layout="mono" (the
    default, used by whisper/diarization) collapses to one channel; layout="stereo"
    (used by separate_background) upmixes a mono source if needed -- demucs expects
    stereo input. Uses planar "s16p" (not packed "s16") so multi-channel output comes
    back shaped (channels, samples) instead of one row of interleaved L/R samples."""
    import av

    container = av.open(path)
    stream = container.streams.audio[0]
    resampler = av.audio.resampler.AudioResampler(format="s16p", layout=layout, rate=target_sr)

    chunks = []
    for frame in container.decode(stream):
        for resampled in resampler.resample(frame):
            chunks.append(resampled.to_ndarray())
    container.close()

    samples = np.concatenate(chunks, axis=1).astype(np.float32) / 32768.0
    return torch.from_numpy(samples), target_sr


def chunk_text(text: str, max_chars: int = 250) -> list[str]:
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


_translation_model = None
_translation_tokenizer = None


def _ensure_translation_model_converted() -> None:
    """One-time conversion of the official (legacy pytorch_model.bin) checkpoint to a
    local safetensors copy. Uses torch.load(weights_only=True) -- PyTorch's own safe
    loading mode -- directly, bypassing transformers' blanket refusal to load any
    non-safetensors checkpoint on torch<2.6.  This is only reasonable because
    TRANSLATION_MODEL_NAME is Meta's own official, widely-used repo; do not reuse this
    pattern for arbitrary/untrusted model repos."""
    if TRANSLATION_MODEL_DIR.exists():
        return

    import torch as _torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

    config = AutoConfig.from_pretrained(TRANSLATION_MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_config(config)

    bin_path = hf_hub_download(TRANSLATION_MODEL_NAME, "pytorch_model.bin")
    state_dict = _torch.load(bin_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)

    TRANSLATION_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(TRANSLATION_MODEL_DIR, safe_serialization=True)
    tokenizer.save_pretrained(TRANSLATION_MODEL_DIR)


def get_translation_model():
    global _translation_model, _translation_tokenizer
    if _translation_model is None:
        _ensure_translation_model_converted()
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        # Runs on CPU deliberately: translation isn't as latency-critical as TTS, and
        # this keeps the GPU's limited VRAM free for VoxCPM2/pyannote.
        _translation_tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL_DIR)
        _translation_model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL_DIR)
    return _translation_model, _translation_tokenizer


def resolve_lang_code(code: str) -> str:
    code = (code or "").strip().lower()
    if code not in NLLB_LANG_CODES:
        raise RuntimeError(
            f"No NLLB language mapping for '{code}'. Add it to NLLB_LANG_CODES in pipeline_lib.py "
            "(find the FLORES-200 code at https://github.com/facebookresearch/flores/tree/main/flores200)."
        )
    return NLLB_LANG_CODES[code]


# --- LLM-based translation (Ollama local-first, Groq free-tier fallback, NLLB as the
# --- final offline-only safety net) -------------------------------------------------
#
# Replaces the old NLLB-only path (and its _brazilianize() regex patch, which existed
# only to paper over NLLB's inability to produce consistent Brazilian Portuguese). An
# LLM prompted directly for natural, spoken Brazilian Portuguese makes that patch moot.
# Also adds: duration-aware phrasing (3 candidates generated, the one whose estimated
# spoken length is closest to the segment's real on-screen time is kept), previous/next
# sentence context, and a per-video terminology dict for name/term consistency.
#
# GPU note (see CLAUDE.md's VRAM section): tested on this project's 6GB card, Ollama's
# default GPU auto-offload competed with a resident VoxCPM2 for the same tight VRAM and
# was dramatically SLOWER as a result (partial GPU/CPU split thrashing: ~95s for a
# 3-token reply) than forcing pure CPU inference (~7s for the same reply, 0 VRAM used).
# Set OLLAMA_LLM_LIBRARY=cpu (as a persistent environment variable, so it applies
# whether Ollama is launched by its own tray app or manually) before relying on this.

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# Rough calibration constant (syllables/second at a normal, unhurried spoken pace) --
# not derived from measuring real VoxCPM2 output, just a reasonable estimate for
# picking between candidate translations without synthesizing all of them first (per
# the explicit ask: "not by synthesizing, for now"). Revisit if real synthesized
# durations turn out to consistently disagree with this heuristic.
SYLLABLES_PER_SECOND = 4.5


def _estimate_syllables(word: str) -> int:
    """Vowel-group counting -- a rough syllable-count heuristic. Most reliable for
    Latin-script phonetic languages (Portuguese, Spanish, Italian, French); a crude but
    harmless overestimate/underestimate elsewhere (non-alphabetic scripts, English's
    many silent letters)."""
    word = word.lower()
    vowels = "aeiouáéíóúâêîôûãõàèìòùäëïöüy"
    count = 0
    prev_was_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_was_vowel:
            count += 1
        prev_was_vowel = is_vowel
    return max(count, 1)


def _estimate_spoken_seconds(text: str, syllables_per_second: float = SYLLABLES_PER_SECOND) -> float:
    words = _WORD_RE.findall(text)
    if not words:
        return 0.0
    return sum(_estimate_syllables(w) for w in words) / syllables_per_second


_LANGUAGE_NAMES = {
    "en": "English", "pt": "Brazilian Portuguese", "es": "Spanish", "fr": "French",
    "de": "German", "it": "Italian", "ja": "Japanese", "ko": "Korean", "zh": "Chinese",
    "ru": "Russian", "ar": "Arabic", "hi": "Hindi", "nl": "Dutch", "pl": "Polish",
    "tr": "Turkish", "vi": "Vietnamese",
}


def _language_name(code: str) -> str:
    code = (code or "").strip().lower()
    return _LANGUAGE_NAMES.get(code, code)


def _build_translation_prompt(
    text: str,
    from_lang: str,
    to_lang: str,
    context: tuple[str | None, str | None] | None,
    target_seconds: float | None,
    terminology: dict[str, str] | None,
) -> str:
    lines = [
        "You are a professional audiovisual translator preparing dialogue for dubbing.",
        f"Translate the sentence below from {_language_name(from_lang)} to {_language_name(to_lang)}.",
        "Prefer natural, spoken, conversational register -- how a real person would "
        "actually say this aloud -- over a stiff, literal translation.",
    ]
    if to_lang.strip().lower() == "pt":
        lines.append(
            "Use Brazilian Portuguese (pt-BR) specifically: pt-BR vocabulary, grammar "
            '(e.g. gerund continuous tense "fazendo" not "a fazer", "você" address), '
            "and spelling -- not European Portuguese."
        )
    prev_sentence, next_sentence = context if context else (None, None)
    if prev_sentence or next_sentence:
        lines.append(
            "For context only -- translate ONLY the sentence marked below, not these: "
            f"the sentence right before it was {prev_sentence!r} and the one right "
            f"after is {next_sentence!r}. Use them only to resolve ambiguity, pronouns, "
            "or tone."
        )
    if terminology:
        lines.append(
            "Use these exact established translations for these recurring terms if "
            f"they appear: {json.dumps(terminology, ensure_ascii=False)}"
        )
    if target_seconds and target_seconds > 0:
        lines.append(
            f"This will be spoken aloud and should take about {target_seconds:.1f} "
            "seconds at a normal speaking pace -- prefer more concise phrasing if the "
            "natural translation would run noticeably longer, and vice versa if it "
            "would run much shorter."
        )
    lines.append(f"\nSentence to translate: {text!r}")
    lines.append(
        "\nRespond with ONLY a JSON object of this exact shape, no markdown fences, no "
        "commentary:\n"
        '{"candidates": ["<candidate 1>", "<candidate 2>", "<candidate 3>"], '
        '"terminology": {"<source term>": "<target rendering>"}}\n'
        "Give 3 meaningfully different candidate translations, not trivial rewordings. "
        '"terminology" should map any proper nouns (names, places) or recurring terms '
        "you translated to how you rendered them -- an empty object if none are worth "
        "tracking for consistency."
    )
    return "\n".join(lines)


_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


def _parse_llm_translation_response(raw_text: str) -> tuple[list[str], dict[str, str]]:
    cleaned = _JSON_FENCE_RE.sub("", raw_text.strip()).strip()
    data = json.loads(cleaned)
    candidates = data.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError(f"LLM response had no 'candidates' list: {raw_text!r}")
    candidates = [str(c).strip() for c in candidates if str(c).strip()]
    if not candidates:
        raise ValueError(f"LLM response's candidates were all empty: {raw_text!r}")
    terminology = data.get("terminology")
    if not isinstance(terminology, dict):
        terminology = {}
    return candidates, {str(k): str(v) for k, v in terminology.items()}


def _select_best_candidate(candidates: list[str], target_seconds: float | None) -> str:
    if not target_seconds or target_seconds <= 0:
        return candidates[0]
    return min(candidates, key=lambda c: abs(_estimate_spoken_seconds(c) - target_seconds))


# Low temperature: this is a structured-extraction/precise-rewording task (exact names,
# exact JSON shape), not creative writing -- a real test run at the default temperature
# both mangled a name ("Royce Moser" -> "Joce") and reversed the terminology mapping
# direction. num_predict is set explicitly because Ollama's /api/chat default output
# budget is small enough to truncate 3 candidates + a terminology object mid-JSON
# (confirmed: a real call failed to parse for exactly this reason before this was added).
_LLM_TEMPERATURE = 0.2
_LLM_MAX_OUTPUT_TOKENS = 800


def _call_ollama(prompt: str, base_url: str, model: str) -> str:
    resp = requests.post(
        f"{base_url}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {"temperature": _LLM_TEMPERATURE, "num_predict": _LLM_MAX_OUTPUT_TOKENS},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _call_groq(prompt: str, model: str, api_key: str) -> str:
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": _LLM_TEMPERATURE,
            "max_tokens": _LLM_MAX_OUTPUT_TOKENS,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


_llm_backend = "unchecked"  # sentinel: distinguishes "not checked yet" from "checked, none available" (None)


def _detect_llm_backend():
    """Checks once per process (cached) which LLM translation backend is available,
    preferring local Ollama (matches this project's offline-first design, see
    CLAUDE.md) over the free-tier Groq API key. Returns (backend_name, config) or None
    if neither is reachable -- translate_text() then uses NLLB, so the tool keeps
    working fully offline with zero setup."""
    global _llm_backend
    if _llm_backend != "unchecked":
        return _llm_backend

    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        if requests.get(f"{ollama_url}/api/tags", timeout=2).ok:
            _llm_backend = ("ollama", {"base_url": ollama_url, "model": os.environ.get("OLLAMA_MODEL", "llama3.2:3b")})
            return _llm_backend
    except requests.RequestException:
        pass

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        _llm_backend = ("groq", {"api_key": groq_key, "model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")})
        return _llm_backend

    _llm_backend = None
    return None


def _translate_with_llm(
    backend: tuple[str, dict],
    text: str,
    from_lang: str,
    to_lang: str,
    context: tuple[str | None, str | None] | None,
    target_seconds: float | None,
    terminology: dict[str, str] | None,
) -> str:
    name, config = backend
    prompt = _build_translation_prompt(text, from_lang, to_lang, context, target_seconds, terminology)
    raw = _call_ollama(prompt, config["base_url"], config["model"]) if name == "ollama" else _call_groq(
        prompt, config["model"], config["api_key"]
    )
    candidates, new_terminology = _parse_llm_translation_response(raw)
    if terminology is not None:
        terminology.update(new_terminology)
    return _select_best_candidate(candidates, target_seconds)


def _translate_with_nllb(text: str, from_lang: str, to_lang: str) -> str:
    """Offline-only fallback, used when no LLM backend is reachable (or an LLM call
    fails). NLLB-200 only has one Portuguese code ("por_Latn", no pt-BR/pt-PT split);
    output quality here is noticeably behind the LLM path (this is the safety net, not
    the primary path)."""
    model, tokenizer = get_translation_model()
    target_code = resolve_lang_code(to_lang)
    tokenizer.src_lang = resolve_lang_code(from_lang)
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(target_code)
    inputs = tokenizer(text, return_tensors="pt")
    out = model.generate(**inputs, forced_bos_token_id=forced_bos_token_id, max_new_tokens=400)
    return tokenizer.batch_decode(out, skip_special_tokens=True)[0]


_no_llm_backend_warned = False


def translate_text(
    text: str,
    from_lang: str,
    to_lang: str,
    context: tuple[str | None, str | None] | None = None,
    target_seconds: float | None = None,
    terminology: dict[str, str] | None = None,
) -> str:
    """Translates text, from_lang -> to_lang, preferring an LLM backend (Ollama, then
    Groq) over NLLB (see _detect_llm_backend). context, if given, is
    (previous_sentence, next_sentence) from the source transcript, used only to help
    the LLM resolve ambiguity -- ignored by the NLLB fallback. target_seconds, if
    given, asks the LLM for a rendering that takes about that long to say aloud, and
    picks the closest of 3 generated candidates by an estimated spoken duration (see
    _estimate_spoken_seconds) -- also ignored by NLLB. terminology, if given, is a
    dict the caller owns and reuses across calls for the same video: consulted for
    established renderings and updated in place with any new ones the LLM reports, so
    names/recurring terms stay consistent across a whole video's segments without a
    separate extraction pass."""
    if not text.strip():
        return ""

    backend = _detect_llm_backend()
    if backend is not None:
        try:
            return _translate_with_llm(backend, text, from_lang, to_lang, context, target_seconds, terminology)
        except Exception as e:
            print(f"LLM translation failed ({e}), falling back to NLLB for this segment.")
    else:
        global _no_llm_backend_warned
        if not _no_llm_backend_warned:
            print(
                "No LLM translation backend available (Ollama unreachable at "
                f"{os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434')}, no "
                "GROQ_API_KEY in .env) -- using NLLB for this session."
            )
            _no_llm_backend_warned = True

    return _translate_with_nllb(text, from_lang, to_lang)


def assign_speaker(diarization, start: float, end: float) -> str:
    best_label, best_overlap = "UNKNOWN", 0.0
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        overlap = max(0.0, min(end, turn.end) - max(start, turn.start))
        if overlap > best_overlap:
            best_overlap, best_label = overlap, speaker
    return best_label


def narrator_label(diarization) -> str:
    totals: dict[str, float] = {}
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        totals[speaker] = totals.get(speaker, 0.0) + (turn.end - turn.start)
    return max(totals, key=totals.get)


# A raw speaker-change shorter than this (in seconds or word count) is treated as
# diarization noise -- e.g. background noise or radio distortion briefly confusing the
# clustering -- and folded back into the surrounding speaker instead of creating a
# spurious mid-sentence voice switch.
MIN_BLOCK_SECONDS = 2.5
MIN_BLOCK_WORDS = 6


def group_by_speaker(whisper_segments, diarization) -> list[tuple[str, str, float, float]]:
    """Merge consecutive same-speaker whisper segments into (speaker_label, text, start, end)
    blocks, then fold overly short/fragmentary blocks into the previous block so brief
    diarization noise doesn't flip the assigned voice mid-narration."""
    raw_blocks: list[list] = []  # [label, text, start, end]
    current_label = None
    current_text: list[str] = []
    current_start = None
    current_end = None

    for segment in whisper_segments:
        label = assign_speaker(diarization, segment.start, segment.end)
        if label != current_label:
            if current_text:
                raw_blocks.append([current_label, " ".join(current_text), current_start, current_end])
            current_label, current_text, current_start = label, [segment.text.strip()], segment.start
        else:
            current_text.append(segment.text.strip())
        current_end = segment.end

    if current_text:
        raw_blocks.append([current_label, " ".join(current_text), current_start, current_end])

    merged: list[list] = []
    for label, text, start, end in raw_blocks:
        duration = end - start
        word_count = len(text.split())
        if merged and duration < MIN_BLOCK_SECONDS and word_count < MIN_BLOCK_WORDS:
            merged[-1][1] = f"{merged[-1][1]} {text}"
            merged[-1][3] = end
        else:
            merged.append([label, text, start, end])

    return [(label, text, start, end) for label, text, start, end in merged]


def _save_multivoice_cache(segment_records: list[dict], sample_rate: int) -> None:
    """segment_records: one entry per transcript line/segment (its chunks already
    concatenated into a single wav) -- timing is assigned per segment, not per TTS
    chunk, so this is the natural cache granularity (see synthesize_voiced_segments)."""
    if CACHE_DIR.exists():
        for f in CACHE_DIR.glob("*"):
            f.unlink()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []
    for i, rec in enumerate(segment_records):
        filename = f"segment_{i:04d}.npy"
        np.save(CACHE_DIR / filename, rec["wav"])
        manifest.append(
            {
                "file": filename,
                "is_narrator": rec["is_narrator"],
                "speaker_label": rec["speaker_label"],
                "start": rec.get("start"),
                "end": rec.get("end"),
            }
        )
    (CACHE_DIR / "manifest.json").write_text(
        json.dumps({"sample_rate": sample_rate, "segments": manifest}, indent=2), encoding="utf-8"
    )


# Time-compressing a line to fit its slot is much less noticeable than the alternative
# (letting it collide with/overlap the next line's start), but compressing too far
# sounds obviously sped-up -- this caps how much we'll ever compress before just
# accepting the overflow instead.
MAX_TIMELINE_COMPRESSION = 0.25


def _fit_duration(wav: np.ndarray, sample_rate: int, target_seconds: float) -> np.ndarray:
    """Pitch-preserving speed-up of wav to fit target_seconds, if it's currently longer
    -- clamped to MAX_TIMELINE_COMPRESSION. Never stretches slower: an audible slow-down
    reads worse than a natural pause, so a line that's too short for its slot just leaves
    the gap rather than being artificially elongated."""
    current_seconds = len(wav) / sample_rate
    if current_seconds <= target_seconds or target_seconds <= 0:
        return wav
    rate = current_seconds / target_seconds
    max_rate = 1.0 / (1.0 - MAX_TIMELINE_COMPRESSION)
    rate = min(rate, max_rate)

    import librosa

    return librosa.effects.time_stretch(wav.astype(np.float32), rate=rate)


def _place_segments_on_timeline(
    placed: list[tuple[float | None, float | None, np.ndarray]], sample_rate: int
) -> np.ndarray:
    """Lays out each segment's audio on an absolute timeline using its (start, end) from
    the original transcript timestamps, instead of naive back-to-back concatenation, so
    the dub's pacing tracks the source video instead of drifting further out of sync the
    longer it runs.

    A segment's start is only honored when it's a real advance past the current cursor --
    manually-added lines and lines loaded from a saved project carry start=end=0 (or a
    duplicated placeholder), not genuine timestamps, so those fall back to playing
    immediately after the previous segment (the original behavior). If a segment's
    natural audio would run past the next *real* timestamp, it's compressed (never
    stretched) to fit -- see _fit_duration.
    """
    if not placed:
        return np.zeros(0, dtype=np.float32)

    starts = [p[0] for p in placed]
    pieces = []
    cursor = 0.0
    for i, (start, _end, wav) in enumerate(placed):
        target_start = start if (start is not None and start > cursor) else cursor
        gap = target_start - cursor
        if gap > 0.005:
            pieces.append(np.zeros(int(gap * sample_rate), dtype=np.float32))
        cursor = target_start

        next_start = next((s for s in starts[i + 1 :] if s is not None and s > target_start), None)
        if next_start is not None:
            available = next_start - target_start
            if len(wav) / sample_rate > available:
                wav = _fit_duration(wav, sample_rate, available)

        pieces.append(wav)
        cursor = target_start + len(wav) / sample_rate

    return np.concatenate(pieces)


_demucs_separator = None


def _get_demucs_separator():
    global _demucs_separator
    if _demucs_separator is None:
        from demucs.api import Separator

        # CPU by default -- the GPU's 6GB VRAM is already tight with VoxCPM2 resident
        # (a 9s reference clip alone caused a CUDA OOM during a cloning test this
        # session), and htdemucs is small enough that CPU inference on a few-minutes
        # clip is an acceptable one-off cost (see get_cached_background).
        _demucs_separator = Separator(model="htdemucs", device="cpu", progress=False)
    return _demucs_separator


def separate_background(video_path: str) -> tuple[int, np.ndarray]:
    """Splits the source video's original audio into vocals (discarded) and everything
    else -- music, ambience, room tone -- via demucs, so it can be mixed back under the
    dubbed narration instead of leaving dead silence where the original mix used to be."""
    separator = _get_demucs_separator()
    waveform, sr = extract_audio_waveform(video_path, target_sr=separator.samplerate, layout="stereo")
    _origin, stems = separator.separate_tensor(waveform, sr)
    background = stems["drums"] + stems["bass"] + stems["other"]
    return separator.samplerate, background.numpy().mean(axis=0)


def get_cached_background(video_path: str) -> tuple[int, np.ndarray]:
    """Runs (or reuses a cached) source separation for video_path, so repeated
    synthesizes for the same video don't re-run demucs -- a CPU-only, multi-minute step
    -- every time."""
    meta_path = BACKGROUND_CACHE_DIR / "meta.json"
    wav_path = BACKGROUND_CACHE_DIR / "background.npy"
    if meta_path.exists() and wav_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("video_path") == str(video_path):
            return meta["sample_rate"], np.load(wav_path)

    sample_rate, wav = separate_background(video_path)
    BACKGROUND_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(wav_path, wav)
    meta_path.write_text(
        json.dumps({"video_path": str(video_path), "sample_rate": sample_rate}), encoding="utf-8"
    )
    return sample_rate, wav


# How much quieter the preserved background bed plays under the narration.
BACKGROUND_GAIN_DB = -12.0


def _mix_with_background(narration_sr: int, narration_wav: np.ndarray, video_path: str) -> np.ndarray:
    bg_sr, bg_wav = get_cached_background(video_path)
    if bg_sr != narration_sr:
        import librosa

        bg_wav = librosa.resample(bg_wav, orig_sr=bg_sr, target_sr=narration_sr)

    bg_wav = bg_wav * (10 ** (BACKGROUND_GAIN_DB / 20))

    length = max(len(narration_wav), len(bg_wav))
    mixed = np.zeros(length, dtype=np.float32)
    mixed[: len(narration_wav)] += narration_wav
    mixed[: len(bg_wav)] += bg_wav

    peak = np.max(np.abs(mixed)) or 1.0
    if peak > 1.0:
        mixed = mixed / peak
    return mixed


def render_from_cache(
    mix_background: bool = False,
    video_path: str | None = None,
    progress_cb=None,
) -> tuple[int, np.ndarray]:
    """Re-render the final audio from the last synthesize_voiced_segments()/
    run_diarized_pipeline() cache without re-running transcription, diarization,
    translation, or TTS.

    mix_background (only meaningful with video_path set) additionally mixes the
    source video's original background audio (music/ambience, vocals removed) under the
    result -- the first run for a video pays a multi-minute CPU-only demucs cost."""
    manifest_path = CACHE_DIR / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("No cached multi-voice run found. Run the pipeline at least once first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample_rate = manifest["sample_rate"]

    placed: list[tuple[float | None, float | None, np.ndarray]] = []
    for entry in manifest["segments"]:
        wav = np.load(CACHE_DIR / entry["file"])
        placed.append((entry.get("start"), entry.get("end"), wav))

    full_wav = _place_segments_on_timeline(placed, sample_rate)

    if mix_background and video_path:
        if progress_cb:
            progress_cb(0.96, "Separating background audio (first run only, can take a few minutes)...")
        full_wav = _mix_with_background(sample_rate, full_wav, video_path)

    return sample_rate, full_wav


def _scaled_progress(progress_cb, lo: float, hi: float):
    def report(fraction: float, desc: str) -> None:
        if progress_cb:
            progress_cb(lo + (hi - lo) * fraction, desc)

    return report


def _project_path(name: str) -> Path:
    safe_name = re.sub(r"[^\w\-]+", "_", name).strip("_") or "project"
    return PROJECTS_DIR / f"{safe_name}.json"


def save_project(name: str, language: str, tagged_text: str, original_text: str = "") -> Path:
    """Save the editable inline-tagged transcript (e.g. "[voice1] hello [voice2] hi"), the
    original-language transcript it was translated from (for side-by-side review after
    reloading), and the source language, so the project can be reloaded later."""
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _project_path(name)
    path.write_text(
        json.dumps(
            {"language": language, "tagged_text": tagged_text, "original_text": original_text},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def list_projects() -> list[str]:
    if not PROJECTS_DIR.exists():
        return []
    return sorted(p.stem for p in PROJECTS_DIR.glob("*.json"))


def load_project(name: str) -> tuple[str, str, str]:
    path = _project_path(name)
    if not path.exists():
        raise RuntimeError(f"No saved project named '{name}' found in {PROJECTS_DIR}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["language"], data["tagged_text"], data.get("original_text", "")


def _regroup_into_sentences(whisper_segments) -> list[dict]:
    """faster-whisper's segments are VAD-chunk boundaries (cut on pauses), which often
    split mid-sentence -- e.g. "...killing his high" / "school sweetheart, but also..."
    as two separate segments. Translating each fragment independently loses the context
    needed for a correct translation (that exact case mistranslated "high school
    sweetheart" into nonsense once split). Regroups at the *word* level (requires
    word_timestamps=True on the transcribe call) into complete sentences instead, each
    with its own (start, end) span taken from its first/last word -- more precise than
    the original per-VAD-chunk timestamps, not less.

    This is a simple end-of-sentence-punctuation heuristic (matching chunk_text()'s
    existing sentence-splitting elsewhere in this file) -- it doesn't special-case
    abbreviations like "U.S." or "Dr.", but that's an existing, accepted limitation
    here, not a new one."""
    words = [w for seg in whisper_segments for w in (seg.words or [])]
    sentences: list[list] = []
    current: list = []
    for w in words:
        current.append(w)
        stripped = w.word.strip()
        if stripped and stripped[-1] in ".!?":
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)

    rows = []
    for group in sentences:
        text = "".join(w.word for w in group).strip()
        if text:
            rows.append({"start": group[0].start, "end": group[-1].end, "text": text})
    return rows


def transcribe_to_segments(
    video_path: str,
    target_lang: str = "pt",
    auto_detect_speakers: bool = False,
    progress_cb=None,
) -> tuple[str, list[dict]]:
    """Transcribe (and machine-translate) for the Manual Voice Assignment table.
    Returns (detected_language, [{"start", "end", "text", "translated_text", "voice"}, ...]),
    with "translated_text" pre-filled so translation mistakes can be fixed by hand before
    synthesizing -- editing it there takes priority over re-translating "text".

    Rows are whole sentences (see _regroup_into_sentences), not raw whisper VAD-chunks --
    translating a sentence fragment independently loses the context needed for a correct
    translation, so segments are first regrouped at the word level before translation.

    If auto_detect_speakers is True, runs the same speaker diarization AND the same
    short-fragment smoothing (group_by_speaker) as run_diarized_pipeline() -- so the
    pre-fill matches what the fully-automatic pipeline would decide, not a noisier,
    unsmoothed guess -- and pre-fills each row's "voice" from it. Treat this as a draft
    to review and correct, not a final answer: diarization is unreliable on noisy
    multi-speaker audio. Requires HF_TOKEN (see load_hf_token). If False, every row starts
    blank (default narrator voice) for you to assign entirely by hand.
    """

    def report(fraction: float, desc: str) -> None:
        if progress_cb:
            progress_cb(fraction, desc)

    report(0.1, "Transcribing...")
    segments, info = get_whisper_model().transcribe(
        video_path, beam_size=5, vad_filter=True, word_timestamps=True
    )
    whisper_segments = list(segments)
    del segments  # an exhausted faster-whisper generator can still hold the model alive

    block_assignments = []  # (start, end, voice)
    if auto_detect_speakers:
        report(0.3, "Detecting speakers...")
        waveform, sample_rate = extract_audio_waveform(video_path)
        diarization = get_diarization_pipeline()({"waveform": waveform, "sample_rate": sample_rate})
        narrator = narrator_label(diarization)
        blocks = group_by_speaker(whisper_segments, diarization)

        preset_keys = list(VOICE_PRESETS.keys())
        alt_labels_seen: list[str] = []
        for label, _text, start, end in blocks:
            if label != narrator:
                if label not in alt_labels_seen:
                    alt_labels_seen.append(label)
                voice = preset_keys[alt_labels_seen.index(label) % len(preset_keys)]
                block_assignments.append((start, end, voice))

    release_transcription_models()

    report(0.4, f"Translating to {target_lang}...")
    sentences = _regroup_into_sentences(whisper_segments)
    # Shared across every sentence in this video, so names/recurring terms translated
    # once stay consistent for the rest of it (see translate_text's terminology param).
    terminology: dict[str, str] = {}
    rows = []
    for i, sentence in enumerate(sentences):
        text = sentence["text"]
        prev_text = sentences[i - 1]["text"] if i > 0 else None
        next_text = sentences[i + 1]["text"] if i + 1 < len(sentences) else None
        translated = (
            translate_text(
                text,
                info.language,
                target_lang,
                context=(prev_text, next_text),
                target_seconds=sentence["end"] - sentence["start"],
                terminology=terminology,
            )
            if text
            else ""
        )
        voice = ""
        # Diarization blocks are contiguous, non-overlapping ranges built from the same
        # whisper segments, so a sentence's owning block is whichever one contains its
        # start time.
        for start, end, block_voice in block_assignments:
            if start <= sentence["start"] <= end:
                voice = block_voice
                break
        rows.append(
            {
                "start": round(sentence["start"], 2),
                "end": round(sentence["end"], 2),
                "text": text,
                "translated_text": translated,
                "voice": voice,
            }
        )

    report(1.0, "Done")
    return info.language, rows


def synthesize_voiced_segments(
    segments: list[dict],  # each: {"label", "text", "translated_text", "voice", "start"?, "end"?}
    from_lang: str | None = None,
    target_lang: str = "pt",
    progress_cb=None,
    draft_mode: bool = False,
    video_path: str | None = None,
    keep_background: bool = False,
):
    """Shared translate+synthesize+cache step used by both the automatic diarized
    pipeline and manual voice assignment. If a segment already carries "translated_text"
    (e.g. hand-edited in the UI to fix a translation mistake, or from a saved project),
    that is used as-is; otherwise "text" is machine-translated from from_lang to
    target_lang. Each segment's "voice" is resolved via resolve_voice() (preset key,
    blank for narrator, or a raw description). A segment's optional "start"/"end"
    (seconds, from the original transcript) place it on the output timeline -- see
    _place_segments_on_timeline -- instead of naive concatenation; omit them (or leave
    both 0/duplicated) to just play it immediately after the previous segment. Every
    segment is cached to disk tagged with its timing so it can be re-rendered later via
    render_from_cache() without redoing any of this work.

    draft_mode uses DRAFT_CFG_VALUE/DRAFT_INFERENCE_TIMESTEPS instead of the normal
    defaults -- much faster, noticeably rougher audio -- for iterating on the pipeline
    itself rather than judging final output quality.

    keep_background (needs video_path) mixes the source video's original background
    audio (music/ambience, vocals removed via demucs) under the result -- see
    render_from_cache. Cached per video, but the first run for a given video pays a
    multi-minute CPU-only cost.

    Returns (annotated_transcript, translated_text, (sample_rate, wav)).
    """
    cfg_value = DRAFT_CFG_VALUE if draft_mode else DEFAULT_CFG_VALUE
    inference_timesteps = DRAFT_INFERENCE_TIMESTEPS if draft_mode else DEFAULT_INFERENCE_TIMESTEPS

    def report(fraction: float, desc: str) -> None:
        if progress_cb:
            progress_cb(fraction, desc)

    needs_translation = any(not (seg.get("translated_text") or "").strip() for seg in segments)
    if needs_translation and not from_lang:
        raise RuntimeError("from_lang is required when a segment has no translated_text to translate from.")

    report(0.05, f"Translating to {target_lang}...")
    annotated_lines = []
    # (label, translated_text, voice_description, is_narrator, start_or_None, end_or_None)
    translated_blocks: list[tuple[str, str, str, bool, float | None, float | None]] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        translated = (seg.get("translated_text") or "").strip()
        if not translated:
            if not text:
                continue
            translated = translate_text(text, from_lang, target_lang)
        is_narrator = not (seg.get("voice") or "").strip()
        voice = resolve_voice(seg.get("voice"))
        label = seg.get("label") or (seg.get("voice") or "").strip() or "narrator"
        annotated_lines.append(f"[{label}] {text or translated}")
        translated_blocks.append((label, translated, voice, is_narrator, seg.get("start"), seg.get("end")))

    report(0.2, "Synthesizing speech...")
    model = get_tts_model()
    segment_records = []
    total_chunks = sum(len(chunk_text(translated)) for _, translated, _, _, _, _ in translated_blocks) or 1
    done = 0
    for label, translated, voice, is_narrator, start, end in translated_blocks:
        chunk_wavs = []
        for chunk in chunk_text(translated):
            full_text = f"{voice}{chunk}"
            chunk_wavs.append(model.generate(text=full_text, cfg_value=cfg_value, inference_timesteps=inference_timesteps))
            done += 1
            report(0.2 + 0.7 * (done / total_chunks), f"Synthesizing chunk {done}/{total_chunks}...")
        segment_records.append(
            {
                "wav": chunk_wavs[0] if len(chunk_wavs) == 1 else np.concatenate(chunk_wavs),
                "is_narrator": is_narrator,
                "speaker_label": label,
                "start": start,
                "end": end,
            }
        )

    _save_multivoice_cache(segment_records, model.tts_model.sample_rate)
    report(0.95, "Placing on timeline...")
    sample_rate, full_wav = render_from_cache(
        mix_background=keep_background,
        video_path=video_path,
        progress_cb=report,
    )
    report(1.0, "Done")

    return (
        "\n".join(annotated_lines),
        "\n".join(translated for _, translated, _, _, _, _ in translated_blocks),
        (sample_rate, full_wav),
    )


def run_diarized_pipeline(video_path: str, target_lang: str = "pt", progress_cb=None):
    """Transcribe -> diarize -> translate -> synthesize with a distinct voice per speaker.

    progress_cb, if given, is called as progress_cb(fraction, desc).
    Returns (annotated_transcript, translated_text, (sample_rate, wav)).
    """
    report = _scaled_progress(progress_cb, 0.0, 0.35)
    report(0.15, "Transcribing...")
    segments, info = get_whisper_model().transcribe(video_path, beam_size=5, vad_filter=True)
    whisper_segments = list(segments)
    del segments  # an exhausted faster-whisper generator can still hold the model alive

    report(0.6, "Detecting speakers...")
    waveform, sample_rate = extract_audio_waveform(video_path)
    diarization = get_diarization_pipeline()({"waveform": waveform, "sample_rate": sample_rate})
    report(1.0, "Done")

    release_transcription_models()

    narrator = narrator_label(diarization)
    blocks = group_by_speaker(whisper_segments, diarization)

    alt_labels_seen: list[str] = []
    segments = []
    for label, text, start, end in blocks:
        if label == narrator:
            segments.append({"label": "NARRATOR", "text": text, "voice": None, "start": start, "end": end})
        else:
            if label not in alt_labels_seen:
                alt_labels_seen.append(label)
            voice = ALT_VOICE_POOL[alt_labels_seen.index(label) % len(ALT_VOICE_POOL)]
            segments.append({"label": label, "text": text, "voice": voice, "start": start, "end": end})

    return synthesize_voiced_segments(
        segments,
        info.language,
        target_lang=target_lang,
        progress_cb=_scaled_progress(progress_cb, 0.35, 1.0),
    )
