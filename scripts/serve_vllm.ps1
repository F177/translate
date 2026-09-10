# Launches VoxCPM2 behind vLLM-Omni's OpenAI-compatible /v1/audio/speech endpoint.
# Requires: pip install vllm vllm-omni  (Linux/WSL + NVIDIA GPU recommended)

vllm serve openbmb/VoxCPM2 --omni --port 8000
