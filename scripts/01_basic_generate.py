"""Generate speech from plain text using VoxCPM2's default voice."""

from pathlib import Path

import soundfile as sf
from voxcpm import VoxCPM

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def main() -> None:
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)

    wav = model.generate(
        text="VoxCPM2 is a local text to speech model that runs entirely on your own machine.",
        cfg_value=2.0,
        inference_timesteps=10,
    )

    out_path = OUTPUT_DIR / "basic.wav"
    sf.write(out_path, wav, model.tts_model.sample_rate)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
