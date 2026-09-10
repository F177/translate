"""Design a brand new voice from a natural-language description.

VoxCPM2 reads a description in parentheses at the start of the text and
synthesizes a voice matching it, with no reference audio required.
"""

from pathlib import Path

import soundfile as sf
from voxcpm import VoxCPM

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

VOICE_DESCRIPTIONS = [
    "(A young woman, gentle and sweet voice)Hello, welcome to VoxCPM2!",
    "(A deep-voiced older man, calm and authoritative)This is a system status update.",
    "(An energetic teenage boy, fast and excited)No way, that actually worked?!",
]


def main() -> None:
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)

    for i, text in enumerate(VOICE_DESCRIPTIONS, start=1):
        wav = model.generate(
            text=text,
            cfg_value=2.0,
            inference_timesteps=10,
        )
        out_path = OUTPUT_DIR / f"design_{i}.wav"
        sf.write(out_path, wav, model.tts_model.sample_rate)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
