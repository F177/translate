"""Clone a voice from a short reference clip (no transcript needed).

Drop a clean, ~5-15 second WAV recording of your own voice at
samples/reference/my_voice.wav before running this.
"""

from pathlib import Path

import soundfile as sf
from voxcpm import VoxCPM

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_WAV = ROOT / "samples" / "reference" / "my_voice.wav"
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
        text="This is my voice, cloned locally by VoxCPM2 from a short reference clip.",
        reference_wav_path=str(REFERENCE_WAV),
        cfg_value=2.0,
        inference_timesteps=10,
    )

    out_path = OUTPUT_DIR / "clone.wav"
    sf.write(out_path, wav, model.tts_model.sample_rate)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
