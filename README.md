# Autonomous Voice-Assisted AI Desktop Agent (Jarvis)

A highly responsive, voice-controlled AI desktop assistant designed for deep system integration. Built primarily for Windows, it can execute terminal commands, read/write files, and chain multi-step actions securely via voice authorization.

---

## 🚀 Key Capabilities

### 🎙️ Advanced Audio & Interaction Pipeline
- **Wake Word Detection**: Uses `openwakeword` for highly efficient CPU-based wake-word detection (`"hey_jarvis"`).
- **Voice Activity Detection**: Powered by `silero-vad` for natural, pause-tolerant speech recording.
- **Accurate Speech-to-Text (STT)**: Uses `faster-whisper` running locally on the CPU (using `medium.en` in cloud mode for near-perfect transcription, or `small.en` locally).
- **Streaming Text-to-Speech (TTS)**: Built with `pyttsx3` using a token-streaming queue, allowing the agent to begin speaking the moment the first few words are generated, minimizing perceived latency.
- **Natural Interruption**: Say "Hey Jarvis" mid-sentence to instantly stop the agent's speech and start recording a new command.
- **Contextual Clarification Loop**: If a command is confusing or lacks context, the agent politely asks for clarification and immediately reopens the microphone without requiring the wake word again.
- **Keyword Shortcuts**: Fast single-word overrides ("stop", "clear", "shutdown") bypass LLM generation entirely for instant execution.

### 🧠 Dual-Engine Brain (Local & Cloud Hybrid)
- **Local Mode**: Uses Ollama (`phi3`) running 100% offline.
- **Cloud Mode**: Connects to the massive **Qwen2.5-72B-Instruct** model via Hugging Face Inference API for advanced coding and logical tasks.
- **Automatic Fallback**: If the 72B model is unavailable, the agent automatically falls back to the highly capable `Qwen2.5-32B-Instruct` cloud model, and then to local `phi3` offline mode to ensure zero downtime.
- **Secure Token Management**: API tokens are loaded dynamically from a local `.env` file (not committed to version control).

### 🛠️ Safe OS Command & File Tools (HITL)
- **Safe Command Execution**: Can run Windows CMD terminal commands (e.g., executing Python scripts, listing directories).
- **File Management**: Ability to read and write files directly on the desktop.
- **Voice-Activated Human-in-the-Loop (HITL)**: Before any command or file operation runs, the system prints the target action, announces "Awaiting authorization," and opens the microphone. It only runs if you verbally say "Yes", "Do it", etc.
- **Multi-Step Tool Chaining**: Capable of chaining up to 5 steps per request (e.g., reading a file, finding a bug, writing a patch, and executing the test script) in a single workflow.

---

## 🛠️ Installation & Setup

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install langchain-huggingface huggingface-hub python-dotenv
   ```
2. **Download Ollama** (for local mode):
   Ensure Ollama is running and download `phi3`:
   ```bash
   ollama pull phi3
   ```
3. **Configuration**:
   Create a `.env` file in the root directory and add your Hugging Face API token:
   ```env
   HF_TOKEN=your_hugging_face_token_here
   ```
4. **Set Mode**:
   Open `main.py` and set `ENGINE_MODE = "cloud"` or `ENGINE_MODE = "local"`.

---

## 🏃 Running the Agent

Run the launcher script in PowerShell:
```powershell
.\run.ps1
```
Once started, wake the agent with **"Hey Jarvis"** followed by your command!
