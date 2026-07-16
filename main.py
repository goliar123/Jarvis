import os
import subprocess
import threading
import sys
import time
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from audio_stream import VoiceAssistantAudio
from faster_whisper import WhisperModel
from agent_brain import AgentBrain
from tts_engine import TextToSpeechEngine

ENGINE_MODE = "cloud" # Set to "local" to run completely offline

class TerminalLoader:
    def __init__(self, desc="Analyzing Prompt..."):
        self.desc = desc
        self.done = False
        self.thread = threading.Thread(target=self.animate)
        
    def animate(self):
        while not self.done:
            for c in ['|', '/', '-', '\\']:
                if self.done: break
                sys.stdout.write(f'\r{self.desc} {c} ')
                sys.stdout.flush()
                time.sleep(0.1)
        sys.stdout.write('\r' + ' '*(len(self.desc)+3) + '\r')
            
    def start(self):
        self.done = False
        self.thread = threading.Thread(target=self.animate)
        self.thread.start()
        
    def stop(self):
        self.done = True
        if self.thread.is_alive():
            self.thread.join()

class DummyHUD:
    def set_state(self, state): pass
    def set_user_text(self, text): pass
    def set_agent_text(self, text): pass
    def stop(self): pass

def main():
    print("Starting Autonomous Voice-Assisted AI Desktop Agent (Phase 3)...")
    
    # Initialize components
    audio_engine = VoiceAssistantAudio(wake_word="hey_jarvis")
    
    whisper_size = "medium.en" if ENGINE_MODE == "cloud" else "small.en"
    print(f"Loading Faster-Whisper Model ({whisper_size} on CPU)...")
    whisper_model = WhisperModel(whisper_size, device="cpu", compute_type="int8")
    
    print("Loading AI Brain...")
    brain = AgentBrain(mode=ENGINE_MODE)
    tts = TextToSpeechEngine()
    
    hud = DummyHUD()
    hud.set_state("READY")
    
    print("All Systems Online! Ready to converse.")
    
    while True:
        try:
            # Only wait if the wake word hasn't already been triggered by an interrupt!
            if not audio_engine.wake_word_event.is_set():
                hud.set_state("LISTENING FOR WAKE WORD")
                audio_engine.wait_for_wake_word()
            
            hud.set_state("RECORDING COMMAND")
            recording_path = audio_engine.record_command("command.wav")
            
            if not recording_path:
                hud.set_state("IGNORED: NO SPEECH")
                continue
            
            if recording_path:
                print("Transcribing command...")
                # Added vad_filter=True to prevent Whisper from hallucinating on silence
                segments, info = whisper_model.transcribe(
                    recording_path, 
                    beam_size=1, 
                    vad_filter=True,
                    condition_on_previous_text=False,
                    initial_prompt="A clear user command to Jarvis. Ignore silence."
                )
                
                transcript = ""
                for segment in segments:
                    transcript += segment.text + " "
                
                transcript = transcript.strip()
                
                hallucinations = [
                    "thank you", "thanks for watching", "please subscribe", 
                    "subscribe to my channel", "bye", "you.", "okay.", "okay",
                    "i want to", "good jarvis", "what?", "who?", "i don't know", 
                    "am i?", "i'm going to", "i'm sorry", "oh, yeah"
                ]
                
                is_hallucination = False
                for h in hallucinations:
                    if h in transcript.lower() and len(transcript) < len(h) + 10:
                        is_hallucination = True
                        break
                        
                if not transcript or is_hallucination or len(transcript) < 2:
                    print(f"\n[Ignored]: Silence or background noise detected. Waiting for next 'Hey Jarvis'...")
                    audio_engine.wake_word_event.clear() # Reset kill switch event
                    hud.set_state("IGNORED BACKGROUND NOISE")
                    if os.path.exists(recording_path):
                        os.remove(recording_path)
                    continue

                # ----- KEYWORD COMMAND INTERCEPTOR -----
                command_word = transcript.lower()
                
                # 1. Stop / Cancel
                if command_word in ["stop", "cancel", "abort"]:
                    print(f"\n[Command]: '{command_word}' recognized. Aborting and returning to sleep.")
                    audio_engine.wake_word_event.clear()
                    if os.path.exists(recording_path): os.remove(recording_path)
                    continue
                    
                # 2. Clear Memory
                if command_word in ["clear", "reset"]:
                    print(f"\n[Command]: '{command_word}' recognized. Wiping conversation memory.")
                    brain.clear_memory()
                    audio_engine.wake_word_event.clear()
                    tts.speak("Memory cleared.")
                    tts.wait()
                    if os.path.exists(recording_path): os.remove(recording_path)
                    continue
                    
                # 3. Shutdown
                if command_word in ["shutdown", "exit", "quit"]:
                    print(f"\n[Command]: '{command_word}' recognized. Shutting down system.")
                    if os.path.exists(recording_path): os.remove(recording_path)
                    raise KeyboardInterrupt
                # ---------------------------------------

                print(f"\n[User]: {transcript}")
                hud.set_user_text(transcript)
                
                # Start TTS listening session
                tts.start_session()
                
                # Pass transcript to Brain and stream output
                interrupted = False
                clarification_triggered = False
                tool_triggered = False
                tool_payload = ""
                first_token = True
                agent_response = ""
                
                loader = TerminalLoader()
                loader.start()
                
                for token in brain.process_input_stream(transcript):
                    if first_token:
                        loader.stop()
                        print(f"\n[Agent]: ", end="", flush=True)
                        if token.startswith("[CLARIFY]"):
                            clarification_triggered = True
                            token = token.replace("[CLARIFY] ", "").replace("[CLARIFY]", "")
                            hud.set_state("CONFUSED. CLARIFYING.")
                        elif token.startswith("[TOOL_CALL]"):
                            tool_triggered = True
                            tool_payload = token.replace("[TOOL_CALL]", "").strip()
                            break # stop processing this LLM response and jump to tool execution
                        else:
                            hud.set_state("SPEAKING")
                        first_token = False
                        
                    if audio_engine.wake_word_event.is_set():
                        print("\n[Interrupted mid-thought!]")
                        hud.set_state("INTERRUPTED!")
                        tts.stop() # Kill TTS playback
                        interrupted = True
                        break # Break LLM streaming loop
                        
                    print(token, end="", flush=True)
                    agent_response += token
                    hud.set_agent_text(agent_response)
                    tts.feed_token(token)
                
                if not interrupted:
                    print("\n")
                    tts.flush()
                    
                    # Tell TTS to terminate naturally after it finishes its queue
                    if tts.queue:
                        tts.queue.put("<STOP>")
                        
                    # Wait for TTS to finish speaking the entire response, OR for a wake word interrupt
                    while tts.process and tts.process.is_alive():
                        if audio_engine.wake_word_event.is_set():
                            print("\n[Interrupted while speaking!]")
                            tts.stop()
                            break
                        time.sleep(0.1)
                    
                    if clarification_triggered:
                        # The agent finished asking the clarification question. Immediately record their answer.
                        audio_engine.trigger_wake_word()
                        continue
                        
                    if tool_triggered:
                        max_tool_steps = 5
                        current_step = 0
                        
                        while tool_triggered and current_step < max_tool_steps:
                            current_step += 1
                            parts = tool_payload.split("|")
                            tool_name = parts[0].strip()
                            tool_arg = parts[1].strip() if len(parts) > 1 else ""
                            tool_content = parts[2].strip() if len(parts) > 2 else ""
                            
                            pending_command = tool_arg
                            
                            print(f"\n[SECURITY] Step {current_step} - Tool: {tool_name}")
                            print(f"  Target: {pending_command}")
                            if tool_name == "write_file":
                                print(f"  Content: {tool_content[:80]}...")
                                
                            # Voice Authorization
                            tts.speak("Awaiting authorization.")
                            tts.wait()
                            
                            audio_engine.trigger_wake_word()
                            approval_path = audio_engine.record_command("approval.wav")
                            
                            if not approval_path:
                                print("\nNo approval given. Cancelling.")
                                tts.speak("Cancelled.")
                                tts.wait()
                                break
                                
                            app_segments, _ = whisper_model.transcribe(approval_path, beam_size=1, vad_filter=True)
                            app_transcript = " ".join([s.text for s in app_segments]).strip().lower()
                            print(f"\n[Approval]: {app_transcript}")
                            
                            if os.path.exists(approval_path):
                                os.remove(approval_path)
                            
                            approved = any(word in app_transcript for word in [
                                "yes", "do it", "approve", "go ahead", "sure", "ok", "yeah", "yep", "go", "execute"
                            ])
                            
                            if not approved:
                                print("\nPermission denied.")
                                tts.speak("Command cancelled.")
                                tts.wait()
                                break
                            
                            # ---- Execute the approved tool ----
                            print(f"\n[Executing]: {tool_name} -> {pending_command}")
                            
                            result_text = ""
                            try:
                                if tool_name == "run_command":
                                    result = subprocess.run(
                                        pending_command, shell=True, 
                                        capture_output=True, text=True, timeout=30
                                    )
                                    result_text = (result.stdout + result.stderr).strip()
                                    if not result_text:
                                        result_text = f"Command completed (exit code {result.returncode})."
                                elif tool_name == "read_file":
                                    with open(pending_command, 'r', encoding='utf-8', errors='replace') as f:
                                        content = f.read()
                                    if len(content) > 3000:
                                        content = content[:3000] + "\n... (truncated)"
                                    result_text = content
                                elif tool_name == "write_file":
                                    parent_dir = os.path.dirname(pending_command)
                                    if parent_dir:
                                        os.makedirs(parent_dir, exist_ok=True)
                                    with open(pending_command, 'w', encoding='utf-8') as f:
                                        f.write(tool_content)
                                    result_text = "File written successfully."
                                else:
                                    result_text = f"Unknown tool: {tool_name}"
                            except subprocess.TimeoutExpired:
                                result_text = "Error: Command timed out after 30 seconds."
                            except Exception as e:
                                result_text = f"Error: {str(e)}"
                                
                            print(f"\n[Result]: {result_text[:300]}{'...' if len(result_text) > 300 else ''}")
                            
                            # ---- Feed result back to agent ----
                            loader = TerminalLoader(desc=f"Processing Step {current_step}...")
                            loader.start()
                            
                            # Reset for next iteration
                            tool_triggered = False
                            tool_payload = ""
                            
                            # Truncate massive results before sending to LLM
                            truncated_result = result_text[:2500] if len(result_text) > 2500 else result_text
                            result_prompt = (
                                f"Tool '{tool_name}' on '{tool_arg}' returned:\n{truncated_result}\n\n"
                                f"If you need another step, use a tool. Otherwise summarize the result."
                            )
                            
                            tts.start_session()
                            agent_response = ""
                            first_tok = True
                            
                            for token in brain.process_input_stream(result_prompt):
                                if first_tok:
                                    loader.stop()
                                    if token.startswith("[TOOL_CALL]"):
                                        # Agent wants another step!
                                        tool_triggered = True
                                        tool_payload = token.replace("[TOOL_CALL]", "").strip()
                                        print(f"\n[Agent]: Chaining to next step...")
                                        break
                                    print(f"\n[Agent]: ", end="", flush=True)
                                    first_tok = False
                                
                                print(token, end="", flush=True)
                                agent_response += token
                                tts.feed_token(token)
                            
                            # If loader never got stopped (no tokens), stop it now
                            if first_tok:
                                loader.stop()
                            
                            if not tool_triggered:
                                # Final response - play TTS and exit loop
                                print("\n")
                                tts.flush()
                                if tts.queue: tts.queue.put("<STOP>")
                                while tts.process and tts.process.is_alive():
                                    if audio_engine.wake_word_event.is_set(): tts.stop(); break
                                    time.sleep(0.1)
                        
                        if current_step >= max_tool_steps and tool_triggered:
                            print("\n[Safety] Max tool steps reached.")
                            tts.speak("Maximum steps reached. Stopping.")
                            tts.wait()
                        
                        continue
                # Clean up recording
                if os.path.exists(recording_path):
                    os.remove(recording_path)
                    
        except KeyboardInterrupt:
            print("\nShutting down agent...")
            tts.stop()
            hud.stop()
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
