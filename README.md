# VoxCPM2 Local Text-to-Speech

Local, offline text-to-speech using [VoxCPM2](https://github.com/OpenBMB/VoxCPM) — a 2B-parameter,
open-source model from OpenBMB that generates 48kHz speech, designs new voices from text
descriptions, clones voices from short reference clips, and covers ~30 languages, all without
sending audio or text to a hosted API.

Companion project for a walkthrough video covering: install → basic generation from Python →
serving behind an OpenAI-style `/v1/audio/speech` endpoint with vLLM-Omni → voice design →
voice cloning → multilingual generation.

## Links

- VoxCPM2 repo: https://github.com/OpenBMB/VoxCPM
- HuggingFace demo/model: https://huggingface.co/spaces/openbmb
- Project site: https://voxcpm.com/en/

## Requirements

- Python >= 3.10, < 3.13 (VoxCPM2 does not support 3.13+; this repo's venv must use one of these)
- PyTorch >= 2.5.0
- NVIDIA GPU with CUDA >= 12.0 (CPU will work but is very slow)

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install PyTorch matching your CUDA version first, e.g.:
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt

# If anything above pulled in numpy 2.x, pin it back down (funasr/voxcpm need numpy<2):
pip install "numpy<2"
```

### Optional: speaker diarization (multi-voice narration)

The "Video -> PT Speech" tab's multi-voice mode (and `scripts/10_diarized_pipeline.py`) uses
[pyannote.audio](https://github.com/pyannote/pyannote-audio) to tell the narrator apart from
other speakers (quoted people, radio chatter, etc.) so each gets a distinct VoxCPM2 voice. Its
models are gated on HuggingFace, so you need to:

1. Create/log into a free account at https://huggingface.co
2. Accept the model terms on both https://huggingface.co/pyannote/speaker-diarization-3.1 and
   https://huggingface.co/pyannote/segmentation-3.0
3. Create a read-access token at https://huggingface.co/settings/tokens
4. Save it in a `.env` file in the project root (never commit this file — it's already
   gitignored):
   ```
   HF_TOKEN=hf_xxxxxxxx
   ```

Without this, the plain single-voice pipeline (`run_pipeline.py`, or the UI checkbox unticked)
still works fully offline with no token needed.

### Optional: LLM-based translation (recommended -- see below for the offline fallback)

`translate_text()` in `pipeline_lib.py` prefers an LLM over the local NLLB model for
noticeably more natural, spoken-register translations (explicit Brazilian Portuguese
when targeting `pt`, context-aware, duration-aware). It tries, in order:

1. **Ollama**, if reachable at `http://localhost:11434` (override with `OLLAMA_BASE_URL`).
   Install it, then pull a model:
   ```powershell
   ollama pull llama3.2:3b
   ```
   `OLLAMA_MODEL` in `.env` overrides the model (default `llama3.2:3b`).

   **If you have an NVIDIA GPU already running VoxCPM2 (see the VRAM note in
   CLAUDE.md), force Ollama to CPU-only** -- tested on a 6GB card, Ollama's default GPU
   auto-offload competed with a resident VoxCPM2 for the same tight VRAM and was
   dramatically *slower* as a result than pure CPU. Set this once (applies whether
   Ollama is later launched by its own tray app or manually):
   ```powershell
   [Environment]::SetEnvironmentVariable("OLLAMA_LLM_LIBRARY", "cpu", "User")
   ```
   then restart Ollama (or your machine) for it to take effect.
2. **Groq** (free tier, serves open-source models -- no local install), if `GROQ_API_KEY`
   is set in `.env`. `GROQ_MODEL` overrides the model (default
   `llama-3.3-70b-versatile`). Get a free key at https://console.groq.com/keys.
3. **NLLB-200** (fully offline, no setup) if neither of the above is reachable -- the
   tool keeps working with zero configuration, just with more literal translations.

## Web UI

```powershell
python app.py
```

Opens a local Gradio page at http://127.0.0.1:7860 with four tabs:

- **Text to Speech** — text in, optional voice-design description, speech out
- **Voice Cloning** — clone from a reference clip, with optional transcript for higher fidelity
- **Video -> Speech** — the full transcribe/translate/narrate pipeline for any target language,
  with a "Multi-voice" toggle for automatic speaker diarization
- **Manual Voice Assignment** — play the video, transcribe+auto-translate into an editable table,
  fix any translation mistakes by hand, assign a voice (`voice1`..`voice8`, previewable, or a
  custom description) per row yourself instead of trusting automatic diarization, and **save the
  project** to re-render in a different target language later without re-transcribing or
  redoing the voice assignment

Both video tabs cache every raw synthesized chunk (`output/cache_multivoice/`), so re-rendering
from a saved project (e.g. after changing a voice assignment) doesn't redo
transcription/diarization/translation/TTS.

## Scripts

Run everything from the project root (`python scripts/01_basic_generate.py`, etc.). Each
script downloads the `openbmb/VoxCPM2` weights from HuggingFace on first run and writes its
output into `output/`.

| Script | What it does |
| --- | --- |
| `scripts/01_basic_generate.py` | Plain text → speech with the default voice |
| `scripts/02_voice_design.py` | Designs new voices from natural-language descriptions (no reference audio) |
| `scripts/03_voice_clone.py` | Clones a voice from a short reference clip in `samples/reference/my_voice.wav` |
| `scripts/04_ultimate_clone.py` | Higher-fidelity cloning using reference audio **and** its transcript |
| `scripts/05_multilingual_demo.py` | Generates the same greeting in 8 different languages |
| `scripts/serve_vllm.ps1` | Launches VoxCPM2 behind vLLM-Omni's OpenAI-compatible server |
| `scripts/06_test_api_client.py` | Calls the running server's `/v1/audio/speech` endpoint |
| `scripts/07_transcribe.py` | Transcribes the video in `source/` with faster-whisper (local STT) |
| `scripts/08_translate_pt.py` | Translates the transcript to pt-BR with Argos Translate (local, offline) |
| `scripts/09_tts_pt.py` | Synthesizes the pt-BR translation with VoxCPM2 into `output/narration_pt.wav` |
| `scripts/run_pipeline.py` | Runs 07 -> 08 -> 09 end to end (single flat narrator voice) |
| `scripts/10_diarized_pipeline.py` | Same, but with speaker diarization: narrator vs. other speakers get distinct voices (needs `HF_TOKEN`, see below) |
| `app.py` | Simple local web UI (Gradio) for all of the above |

### Video transcribe -> translate -> speak pipeline

Drop a video file in `source/`, then run:

```powershell
python scripts/run_pipeline.py
```

This transcribes the video's audio (`output/transcript.txt`), translates it to Portuguese
(`output/transcript_pt.txt`), and narrates the translation with VoxCPM2
(`output/narration_pt.wav`). You can also run the three steps individually
(`07_transcribe.py`, `08_translate_pt.py`, `09_tts_pt.py`) to inspect the intermediate
transcript/translation before synthesizing audio.

**Note:** this standalone script path (07/08/09/`run_pipeline.py`) still uses Argos Translate,
which is en->pt only here and reads as European Portuguese rather than Brazilian phrasing. The
web UI (`app.py`) instead uses NLLB-200 (see "Translation and multi-language" below), which
covers ~200 languages with more consistent quality and was the more scalable choice once
dubbing many videos into many languages became the goal -- this older script path was left
as-is since it's just a quick single-language CLI option, not the primary workflow anymore.

### Multi-voice narration (speaker diarization)

`scripts/10_diarized_pipeline.py` (and the UI's "Multi-voice" checkbox) additionally run
speaker diarization so quoted people, radio chatter, etc. don't get read in the same flat
narrator voice as the rest of the story. It:

1. Diarizes the video's audio with pyannote to find distinct speakers and label their turns
2. Assigns whichever speaker talks the most as the "narrator" (typically the reporter)
3. Groups the transcript into narrator/non-narrator blocks and translates each separately
4. Synthesizes narrator blocks in the default voice, and cycles each other speaker through the
   8-voice pool (`VOICE_PRESETS` in `pipeline_lib.py`)

Diarization on noisy audio (background noise, radio static, overlapping voices) can
mislabel brief moments, occasionally flipping the assigned voice mid-sentence; short/noisy
speaker-change fragments are folded back into the surrounding speaker to reduce this
(`MIN_BLOCK_SECONDS`/`MIN_BLOCK_WORDS` in `pipeline_lib.py`), but it isn't perfect. If it
still misassigns voices on your video, use the **Manual Voice Assignment** UI tab instead —
you decide which row gets which voice rather than trusting the automatic detector.

Output: `output/transcript_annotated.txt` (tagged `[NARRATOR]` / `[SPEAKER_XX]` per block),
`output/transcript_pt_multivoice.txt`, and `output/narration_pt_multivoice.wav`. Requires
`HF_TOKEN` (see Setup above); without it this step raises a clear error telling you what to do.

### Translation and multi-language / reusable projects

The web UI translates with **NLLB-200** (`facebook/nllb-200-distilled-600M`, via
`transformers`, run on CPU to keep the GPU free for VoxCPM2), covering ~200 languages from one
local model instead of needing a separate downloaded package per language pair. Language codes
are ISO 639-1 (what faster-whisper detects, e.g. `en`, `pt`, `es`) mapped internally to NLLB's
FLORES-200 codes via `NLLB_LANG_CODES` in `pipeline_lib.py` -- add an entry there for any
language not already listed. The official model repo only ships a legacy `pytorch_model.bin`,
which `transformers` now refuses to load directly on torch<2.6, so `pipeline_lib.py` converts
it to a local safetensors copy once (`.cache/nllb-200-distilled-600M-safetensors/`, gitignored)
the first time it's used.

For dubbing the same video into several languages: in **Manual Voice Assignment**, transcribe
and assign voices once, then **Save Project** (stored in `output/projects/<name>.json` as
start/end/text/voice -- deliberately *not* the translation, which is language-specific and
always regenerated fresh). Later, **Load Project**, change the **Target language** dropdown,
and **Synthesize** again -- this re-translates and re-renders using the same segment structure
and voice assignments, without re-transcribing, re-diarizing, or reassigning anything by hand.

### Voice presets

`pipeline_lib.py`'s `VOICE_PRESETS` defines 8 voice-design descriptions (`voice1`..`voice8`),
previewable in the UI. Edit the dict (or rely on `resolve_voice`'s raw-value fallback) to
change what's available -- any text works as a voice tag, not just the presets.

There's no built-in audio-effects/mic-simulation system (bodycam/radio/phone filters, etc.) --
that was deliberately removed in favor of applying such effects downstream in a real video
editor (e.g. DaVinci Resolve, CapCut) after the dub is exported, rather than baking them into
the generated audio.

### Speed

`DEFAULT_INFERENCE_TIMESTEPS` in `pipeline_lib.py` is set to 6 (down from VoxCPM2's documented
default of 10), which measured ~24% faster generation with no noticeable quality loss in
informal listening. `DEFAULT_CFG_VALUE` is left at VoxCPM2's default (2.0) deliberately --
lowering it would weaken how strongly generation follows a voice-design description, directly
undermining the multi-voice features above. Raise `DEFAULT_INFERENCE_TIMESTEPS` back toward 10
if you notice quality issues.

`torch.compile` (via installing a Windows Triton build) was tried for a further, quality-free
speedup but hits a reproducible PyTorch-on-Windows bug (`FileExistsError: [WinError 183]` in
torchinductor's compile cache, on torch 2.5.1) that two targeted workarounds didn't fix, so it
was reverted -- do not `pip install triton`/`triton-windows` in this venv, as VoxCPM2
auto-enables `torch.compile` whenever `triton` is importable and every generation call will
crash. This may be worth revisiting on a newer torch version if VoxCPM2 ever supports one.

### Voice cloning setup

Record a clean 5-15 second WAV of your own voice and save it as:

```
samples/reference/my_voice.wav
```

For `04_ultimate_clone.py`, also edit the `REFERENCE_TRANSCRIPT` variable in the script to the
exact words spoken in that clip.

### Serving with vLLM-Omni

vLLM-Omni (an official vLLM sub-project) exposes VoxCPM2 through the same
`/v1/audio/speech` shape as OpenAI's TTS API, so any existing OpenAI-TTS client code can point
at it by changing the base URL. This currently needs Linux/WSL2 with an NVIDIA GPU.

```bash
pip install vllm vllm-omni
vllm serve openbmb/VoxCPM2 --omni --port 8000
```

Test it directly with curl:

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"openbmb/VoxCPM2","input":"Hello!","voice":"default"}' \
  --output out.wav
```

Or from Python with `scripts/06_test_api_client.py`.

## Troubleshooting

- **`TypeError: generate() got an unexpected keyword argument ...`** — VoxCPM2 is new and its
  Python API may shift between releases. Verified signature for `voxcpm==2.0.3`:
  `generate(text, prompt_wav_path=None, prompt_text=None, reference_wav_path=None, cfg_value=2.0,
  inference_timesteps=10, min_len=2, max_len=4096, normalize=False, denoise=False, ...)` — notably
  there is **no `seed` argument** despite some docs mentioning one. If a future version changes
  this again, check with:
  ```powershell
  python -c "import inspect; from voxcpm import VoxCPM; print(inspect.signature(VoxCPM._generate))"
  ```
  and adjust the keyword arguments in the relevant script accordingly.
- **`RuntimeError: Library cublas64_12.dll is not found or cannot be loaded`** (faster-whisper on
  Windows with CUDA) — ctranslate2 needs cuBLAS/cuDNN on `PATH`, not just as a DLL search directory.
  `07_transcribe.py` already works around this by prepending torch's bundled copies
  (`.venv/Lib/site-packages/torch/lib`) to `PATH` at import time.
- **Slow generation** — confirm PyTorch sees your GPU (`python -c "import torch; print(torch.cuda.is_available())"`).
  On CPU-only machines, expect generation to take much longer than real time. On a 6GB GPU expect
  a 2B-param model at `cfg_value=2.0` to run near the VRAM/compute ceiling — a multi-minute video
  can take 15-20+ minutes to fully narrate; this is expected, not a hang (check
  `nvidia-smi` to confirm GPU utilization is actually high, not stuck at 0%).
- **`pip install pyannote.audio` silently upgrades torch to 2.14 and numpy to 2.x, breaking
  everything else** — the latest pyannote.audio (4.x) requires `torch>=2.8` and pulls in
  `numpy>=2`, which conflicts with VoxCPM2/funasr (`numpy<2`) and the CUDA-pinned torch build.
  `requirements.txt` already pins the compatible older set
  (`pyannote.audio==3.3.2`, `pyannote.core==5.0.0`, `pyannote.metrics==3.2.1`,
  `pyannote.pipeline==3.0.1`) — if you ever `pip install` something pyannote-related directly,
  re-run `pip install "numpy<2" "torch==2.5.1" "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cu121`
  afterward and check with `pip check`.
