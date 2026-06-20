import re
import multiprocessing

def _speak_worker_stream(q, rate):
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty('rate', rate)
    voices = engine.getProperty('voices')
    for voice in voices:
        if "Zira" in voice.name or "Female" in voice.name:
            engine.setProperty('voice', voice.id)
            break
    
    while True:
        try:
            # Block until a sentence is ready
            text = q.get(block=True)
            if text == "<STOP>":
                break
            if text.strip():
                engine.say(text)
                engine.runAndWait()
        except KeyboardInterrupt:
            break
        except Exception:
            break

class TextToSpeechEngine:
    def __init__(self, rate=175):
        print("Initializing TTS Engine (pyttsx3 streaming)...")
        self.rate = rate
        self.process = None
        self.queue = None
        self.buffer = ""

    def start_session(self):
        """Starts a new TTS session, ready to receive tokens."""
        self.stop()
        self.queue = multiprocessing.Queue()
        self.process = multiprocessing.Process(target=_speak_worker_stream, args=(self.queue, self.rate))
        self.process.start()
        self.buffer = ""

    def feed_token(self, token: str):
        """Feeds a token into the buffer. If a sentence boundary is found, puts it in the queue."""
        if not self.queue:
            return
        
        self.buffer += token
        
        # Simple sentence boundary detection
        if any(punct in self.buffer for punct in ['.', '!', '?', '\n']):
            # Split by capturing the punctuation mark
            parts = re.split(r'([.!?\n]+)', self.buffer, 1)
            if len(parts) >= 2:
                sentence = parts[0] + parts[1]
                self.buffer = parts[2] if len(parts) > 2 else ""
                
                clean_sentence = self._clean_markdown(sentence)
                if clean_sentence.strip():
                    self.queue.put(clean_sentence)

    def flush(self):
        """Speaks whatever is left in the buffer."""
        if self.buffer and self.queue:
            clean_sentence = self._clean_markdown(self.buffer)
            if clean_sentence.strip():
                self.queue.put(clean_sentence)
            self.buffer = ""

    def speak(self, text: str):
        """Legacy method for non-streaming full text."""
        self.start_session()
        self.feed_token(text)
        self.flush()

    def stop(self):
        """Instantly cuts off ongoing speech."""
        if self.process and self.process.is_alive():
            print("\n[TTS] Interrupted!")
            self.process.terminate()
            self.process.join()
            self.process = None
            self.queue = None

    def wait(self):
        if self.queue:
            self.queue.put("<STOP>")
        if self.process:
            self.process.join()

    def _clean_markdown(self, text: str) -> str:
        text = text.replace('*', '')
        text = text.replace('_', '')
        text = text.replace('#', '')
        return text
