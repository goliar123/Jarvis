# Autonomous Voice-Assisted AI Desktop Agent

A completely local, fully autonomous voice assistant designed for deep system integrations. Built primarily for Windows.

## Current Capabilities (Phase 3 Complete)
- **Wake Word Detection**: Uses `openwakeword` for highly efficient CPU-based wake word detection (`"hey_jarvis"`).
- **Voice Activity Detection**: Uses `silero-vad` for natural, pause-tolerant speech recording.
- **Local STT**: Implemented via `faster-whisper` (`tiny.en`) running purely on the CPU using int8 quantization.
- **LLM Brain**: Uses LangGraph and Ollama (`phi3` or `llama3.2:1b`) for short-term memory and precise agentic reasoning.
- **Latency-Optimized TTS**: Uses `pyttsx3` with multiprocessing. Features token-streaming so the agent speaks its response synchronously as the LLM generates the text, achieving ultra-low perceived latency.
- **Instant Interruption**: Say the wake word *while* the agent is talking to instantly silence it and provide a new command!

## Future Scope: GPU Acceleration
Currently, this prototype is explicitly optimized for **CPU-only execution** (tested on an Intel i5). While this ensures maximum compatibility and privacy for standard laptops, **running LLMs and STT models purely on a CPU is an inherent bottleneck**. 

For systems equipped with dedicated GPUs (e.g., NVIDIA RTX 30xx/40xx series):
- **Ollama** will automatically utilize the VRAM, resulting in near-instantaneous TTFT (Time To First Token).
- **Faster-Whisper** can be configured to use `device="cuda"`, accelerating Speech-to-Text transcription from seconds down to milliseconds.
- This will allow the usage of much larger, more capable LLMs (like `Llama-3-8B`) without sacrificing responsiveness.
