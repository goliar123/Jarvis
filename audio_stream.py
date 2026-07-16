import sounddevice as sd
import numpy as np
import wave
import time
import torch
import openwakeword
import winsound
import threading
import queue
from openwakeword.model import Model

class VoiceAssistantAudio:
    def __init__(self, wake_word="hey_jarvis", vad_threshold=0.5, silence_duration=2.0):
        print("Initializing Audio Engine (Continuous Threading)...")
        openwakeword.utils.download_models()
        self.oww_model = Model(wakeword_models=[wake_word])
        self.wake_word_name = wake_word
        
        # Load Silero VAD
        self.vad_model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                               model='silero_vad',
                                               force_reload=False)
        self.vad_threshold = vad_threshold
        self.silence_duration = silence_duration
        
        self.RATE = 16000
        self.CHUNK = 1280
        self.CHANNELS = 1

        self.audio_queue = queue.Queue(maxsize=30) # ~2.4 seconds of buffered audio
        self.wake_word_event = threading.Event()
        self.stop_thread = False
        
        # Start daemon background thread
        self.thread = threading.Thread(target=self._audio_thread_loop, daemon=True)
        self.thread.start()

    def _audio_thread_loop(self):
        """Continuously pulls audio from microphone so it's always listening."""
        with sd.InputStream(samplerate=self.RATE, channels=self.CHANNELS, dtype='int16', blocksize=self.CHUNK) as stream:
            while not self.stop_thread:
                audio_data, _ = stream.read(self.CHUNK)
                audio_np = audio_data.flatten()
                
                # Maintain buffer for recording seamlessly
                if self.audio_queue.full():
                    try:
                        self.audio_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.audio_queue.put(audio_np)
                
                # Check for wake word if not already triggered
                if not self.wake_word_event.is_set():
                    prediction = self.oww_model.predict(audio_np)
                    max_score = max(prediction.values()) if prediction else 0.0
                    
                    if max_score > 0.5:
                        print(f"\nWake word detected! Score: {max_score:.2f}")
                        self.wake_word_event.set()
                        # Flush the queue so we only capture audio spoken AFTER the wake word!
                        while not self.audio_queue.empty():
                            try:
                                self.audio_queue.get_nowait()
                            except queue.Empty:
                                break

    def wait_for_wake_word(self):
        """Blocks until the background thread detects the wake word."""
        # Flush the openwakeword buffer to prevent ghost triggers
        for _ in range(30):
            self.oww_model.predict(np.zeros(self.CHUNK, dtype=np.int16))
            
        print(f"\nListening for wake word: '{self.wake_word_name}'...")
        self.wake_word_event.clear()
        
        # Flush queue
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
                
        self.wake_word_event.wait() # Block until the daemon thread sets the event
        return True

    def trigger_wake_word(self):
        """Manually trigger the wake word event and flush the queue (useful for clarification)."""
        self.wake_word_event.set()
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def record_command(self, output_file="command.wav"):
        """Records command from the continuous queue until silence is detected."""
        print("Recording command...")
        frames = []
        silence_start_time = None
        has_spoken = False
        
        wait_start_time = time.time()
        chunk_count = 0
        
        while True:
            audio_np = self.audio_queue.get() # Pulls from background thread
            frames.append(audio_np)
            chunk_count += 1
            
            # VAD logic (Silero strictly requires 512 samples at 16000Hz)
            vad_chunk = audio_np[:512]
            audio_tensor = torch.from_numpy(vad_chunk).float() / 32768.0
            speech_prob = self.vad_model(audio_tensor, self.RATE).item()
            
            # Ignore VAD triggers for the first 5 chunks (~400ms) to prevent falsely triggering
            # on the tail echo of the wake word, but keep recording the audio!
            if chunk_count > 5:
                if speech_prob > self.vad_threshold:
                    if not has_spoken:
                        print("Speech detected, recording...")
                    has_spoken = True
                    silence_start_time = None
                else:
                    if has_spoken:
                        if silence_start_time is None:
                            silence_start_time = time.time()
                        elif time.time() - silence_start_time > self.silence_duration:
                            print("\nEnd of command detected, processing...")
                            winsound.Beep(800, 100)
                            winsound.Beep(1200, 150)
                            break
                    else:
                        # Timeout if the user doesn't say anything for 5 seconds after "Hey Jarvis"
                        if time.time() - wait_start_time > 5.0:
                            print("\nNo speech detected. Aborting...")
                            self.wake_word_event.clear()
                            return None

        # Flush OWW model again to absorb the command we just spoke
        for _ in range(30):
            self.oww_model.predict(np.zeros(self.CHUNK, dtype=np.int16))

        all_frames = np.concatenate(frames)
        with wave.open(output_file, 'wb') as wf:
            wf.setnchannels(self.CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(self.RATE)
            wf.writeframes(all_frames.tobytes())
            
        # CRITICAL FIX: Clear the interrupt event now that we successfully captured a command.
        # This allows the background thread to start listening for "Hey Jarvis" again.
        self.wake_word_event.clear()
            
        return output_file
