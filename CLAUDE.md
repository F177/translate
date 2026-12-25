# CLAUDE.md

Environment constraints for this repo. Read before touching dependencies, torch/CUDA
setup, or translation/TTS device placement — violating any of these breaks the local
pipeline in ways that are easy to cause and annoying to diagnose (a silent version bump
at install time turning into a runtime crash later, not an install-time error).

## Python version

Python >= 3.10, < 3.13. VoxCPM2 does not support 3.13+; this repo's `.venv` must use
3.10, 3.11, or 3.12.

## The dependency pin stack (numpy / torch / pyannote)

Three packages fight over `numpy`/`torch` versions here:

- **`numpy < 2`** — required by `funasr`/`voxcpm`.
- **`torch == 2.5.1`, `torchaudio == 2.5.1`** (CUDA 12.1 build) — required by VoxCPM2
  (`torch >= 2.5.0`), pinned exactly for a reproducible environment:
  `pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121`
- **`pyannote.audio == 3.3.2`** (+ `pyannote.core==5.0.0`, `pyannote.metrics==3.2.1`,
  `pyannote.pipeline==3.0.1`) — the latest pyannote.audio (4.x) requires `torch>=2.8` and
  `numpy>=2`, which conflicts with both pins above.

**Never `pip install pyannote.audio` (or any pyannote package) without pinning to the
exact versions above.** A bare `pip install pyannote.audio` silently pulls in torch 2.14+
and numpy 2.x, breaking VoxCPM2/funasr in ways that surface later as confusing runtime
errors, not an install-time failure.

If any install pulls in numpy 2.x, pin it back down: `pip install "numpy<2"`. If any
install upgrades torch, reinstall the pinned CUDA build (command above).

## Triton / `torch.compile` is prohibited

Do **not** `pip install triton` or `triton-windows` in this venv. VoxCPM2 auto-enables
`torch.compile` whenever `triton` is importable, and `torch.compile` hits a reproducible
`WinError 183` in torchinductor's compile cache (torch 2.5.1 on Windows) that crashes
every generation call. This was already tried and reverted once — don't re-attempt it
without first solving that crash on a newer torch version VoxCPM2 supports.

## Translation runs on CPU, deliberately

`pipeline_lib.py`'s NLLB translation model is loaded and run on CPU on purpose (see
`get_translation_model()`) — this is not an oversight to "fix" by moving it to CUDA. The
GPU has only 6GB of VRAM, and VoxCPM2 (a 2B-param model) already sits near that ceiling
by itself — confirmed directly this project: encoding just a 9-second reference clip for
voice cloning caused a CUDA OOM. Moving translation onto the GPU would compete with
VoxCPM2 for that same limited headroom. Don't move translation to GPU without first
confirming the target machine has meaningfully more than 6GB VRAM free, and even then
treat it as a deliberate tradeoff to raise, not a drop-in "free" optimization.

## Ollama (LLM translation) must run CPU-only, same reasoning as above

`pipeline_lib.py`'s `translate_text()` prefers an LLM over NLLB (Ollama first, then a
Groq API key, then NLLB as the offline fallback — see README.md). **Ollama's default GPU
auto-offload must be disabled** the same way GPU translation is avoided above: tested
directly on this project's 6GB card, a resident VoxCPM2 plus Ollama's default behavior
(partial GPU offload of a 3B model) caused severe contention — a trivial 3-token reply
took ~95s and visibly slowed concurrent VoxCPM2 synthesis. Forcing pure CPU
(`OLLAMA_LLM_LIBRARY=cpu`) fixed both: ~7s for the same reply, 0 extra VRAM used, and no
slowdown to concurrent GPU work. Set this as a persistent user environment variable (see
README.md's LLM translation setup section) — not just for the current shell — since
Ollama is normally launched by its own auto-starting tray app, not manually.

## Working agreement

- Plan before implementing. State which files and functions you'll change and wait
  for confirmation on anything touching more than one module.
- Do not refactor code you weren't asked to change. The caching layer
  (output/cache_multivoice/) and the saved-project format work — leave them alone.
- Saved projects store start/end/text/voice only. Never persist the translation;
  it's language-specific and always regenerated.

## VRAM budget (6GB card)

Only one model may be resident at a time. Confirmed OOM: encoding a 9s reference
clip for voice cloning with VoxCPM2 already loaded. Any new stage must load,
work, free, exit — not hold alongside VoxCPM2.

## VoxCPM2 API

generate() has NO seed argument. Verified for voxcpm==2.0.3:
generate(text, prompt_wav_path=None, prompt_text=None, reference_wav_path=None,
cfg_value=2.0, inference_timesteps=10, min_len=2, max_len=4096,
normalize=False, denoise=False, ...)

DEFAULT_INFERENCE_TIMESTEPS=6 and DEFAULT_CFG_VALUE=2.0 are deliberate. Lowering
cfg_value weakens voice-design adherence — do not "optimize" it.

## Rule: run `pip check` after any dependency change

Any time a dependency is added, removed, or upgraded — via `pip install`, editing
`requirements.txt`, or anything else — run `pip check` immediately afterward and resolve
any reported conflict before considering the change done. This is the cheapest way to
catch a silent numpy/torch/pyannote version bump (see above) before it turns into a
runtime crash instead of a clear install-time warning.

## More detail

`README.md`'s Setup, Troubleshooting, and Speed sections cover the same constraints with
exact commands and the full `WinError 183` context — this file is the condensed,
always-check-first version.
