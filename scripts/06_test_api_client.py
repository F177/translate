"""Test the OpenAI-style /v1/audio/speech endpoint served by vLLM-Omni.

Start the server first with scripts/serve_vllm.ps1 (or the equivalent
`vllm serve openbmb/VoxCPM2 --omni --port 8000` on Linux/WSL), then run this.
"""

from pathlib import Path

import requests

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

SERVER_URL = "http://localhost:8000/v1/audio/speech"


def main() -> None:
    response = requests.post(
        SERVER_URL,
        json={
            "model": "openbmb/VoxCPM2",
            "input": "Hello from the OpenAI-compatible VoxCPM2 endpoint!",
            "voice": "default",
        },
        timeout=60,
    )
    response.raise_for_status()

    out_path = OUTPUT_DIR / "api_test.wav"
    out_path.write_bytes(response.content)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
