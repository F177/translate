""""Ultimate" cloning: reference audio + its transcript for the closest match.

Providing the exact transcript of the reference clip lets VoxCPM2 lock onto
timbre, pacing, and expression more precisely than reference audio alone.
"""

from pathlib import Path

import soundfile as sf
from voxcpm import VoxCPM

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_WAV = ROOT / "samples" / "reference" / "my_voice.wav"
REFERENCE_TRANSCRIPT = "Exact words spoken in my_voice.wav go here."
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def main() -> None:
    if not REFERENCE_WAV.exists():
        raise FileNotFoundError(
            f"Reference clip not found: {REFERENCE_WAV}\n"
            "Record a short, clean sample of your voice and save it there first."
        )

    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)

    wav = model.generate(
        text="This is an ultimate cloning demonstration using VoxCPM2.",
        prompt_wav_path=str(REFERENCE_WAV),
        prompt_text=REFERENCE_TRANSCRIPT,
        cfg_value=2.0,
        inference_timesteps=10,
    )

    out_path = OUTPUT_DIR / "ultimate_clone.wav"
    sf.write(out_path, wav, model.tts_model.sample_rate)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
