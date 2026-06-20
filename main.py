import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import time
from audio_stream import VoiceAssistantAudio
from faster_whisper import WhisperModel
from agent_brain import AgentBrain
from tts_engine import TextToSpeechEngine

def main():
    print("Starting Autonomous Voice-Assisted AI Desktop Agent (Phase 3)...")
    
    # Initialize components
    audio_engine = VoiceAssistantAudio(wake_word="hey_jarvis")
    
    print("Loading Faster-Whisper Model (small.en on CPU)...")
    # Load Whisper Model on CPU using INT8 quantization for speed
    whisper_model = WhisperModel("small.en", device="cpu", compute_type="int8")
    # Initialize the Brain
    brain = AgentBrain(model_name="phi3")
    tts = TextToSpeechEngine()
    
    print("All Systems Online! Ready to converse.")
    
    while True:
        try:
            # Only wait if the wake word hasn't already been triggered by an interrupt!
            if not audio_engine.wake_word_event.is_set():
                audio_engine.wait_for_wake_word()
            
            # The wake word is definitely set. Record!
            recording_path = audio_engine.record_command("command.wav")
            
            if recording_path:
                print("Transcribing command...")
                # Added vad_filter=True to prevent Whisper from hallucinating on silence
                segments, info = whisper_model.transcribe(
                    recording_path, 
                    beam_size=5, 
                    vad_filter=True,
                    condition_on_previous_text=False,
                    initial_prompt="Hey Jarvis, execute the Python script on my Windows desktop. Code, command, file, terminal, script, directory."
                )
                
                transcript = ""
                for segment in segments:
                    transcript += segment.text + " "
                
                transcript = transcript.strip()
                
                # Whisper often hallucinates these phrases on pure silence or static
                hallucinations = [
                    "thank you", "thanks for watching", "please subscribe", 
                    "subscribe to my channel", "bye", "you.", "okay.", "okay"
                ]
                
                is_hallucination = False
                for h in hallucinations:
                    # If the transcript is basically just the hallucination, ignore it
                    if h in transcript.lower() and len(transcript) < len(h) + 10:
                        is_hallucination = True
                        break
                        
                if not transcript or is_hallucination or len(transcript) < 2:
                    print(f"\n[Ignored]: Silence or background noise detected. Waiting for next 'Hey Jarvis'...")
                    audio_engine.wake_word_event.clear() # Reset kill switch event
                    if os.path.exists(recording_path):
                        os.remove(recording_path)
                    continue

                print(f"\n[User]: {transcript}")
                
                # Start TTS listening session
                tts.start_session()
                
                # Pass transcript to Brain and stream output
                print(f"\n[Agent]: ", end="", flush=True)
                interrupted = False
                for token in brain.process_input_stream(transcript):
                    if audio_engine.wake_word_event.is_set():
                        print("\n[Interrupted mid-thought!]")
                        tts.stop() # Kill TTS playback
                        interrupted = True
                        break # Break LLM streaming loop
                        
                    print(token, end="", flush=True)
                    tts.feed_token(token)
                
                if not interrupted:
                    print("\n")
                    tts.flush()
                # Clean up recording
                if os.path.exists(recording_path):
                    os.remove(recording_path)
                    
        except KeyboardInterrupt:
            print("\nShutting down agent...")
            tts.stop()
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
