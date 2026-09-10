"""Generate the same greeting in several of VoxCPM2's ~30 supported languages."""

from pathlib import Path

import soundfile as sf
from voxcpm import VoxCPM

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLES = {
    "en": "Hello, this is a local text to speech test in English.",
    "es": "Hola, esta es una prueba local de texto a voz en español.",
    "fr": "Bonjour, ceci est un test local de synthèse vocale en français.",
    "de": "Hallo, dies ist ein lokaler Text-zu-Sprache-Test auf Deutsch.",
    "zh": "你好,这是一次本地的中文语音合成测试。",
    "ja": "こんにちは、これは日本語のローカル音声合成テストです。",
    "ko": "안녕하세요, 이것은 한국어 로컬 음성 합성 테스트입니다.",
    "pt": "Olá, este é um teste local de conversão de texto em fala em português.",
}


def main() -> None:
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)

    for lang, text in SAMPLES.items():
        wav = model.generate(
            text=text,
            cfg_value=2.0,
            inference_timesteps=10,
        )
        out_path = OUTPUT_DIR / f"multilingual_{lang}.wav"
        sf.write(out_path, wav, model.tts_model.sample_rate)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
