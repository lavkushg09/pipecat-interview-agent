import uuid
from pipecat.services.tts_service import TTSService
from pipecat.frames.frames import AudioRawFrame, EndFrame
import subprocess
import tempfile
import time
import os

class PiperTTSService(TTSService):
    def __init__(self, model_path: str, sample_rate: int = 22050):
        # super().__init__()
        super().__init__(sample_rate=sample_rate)
        self.model_path = model_path
        # self.sample_rate = sample_rate

    async def run_tts(self, text: str):
        """Async generator that yields audio frames from Piper TTS."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name

        # Run Piper CLI to synthesize
        subprocess.run(
            ["piper", "--model", self.model_path, "--output_file", wav_path],
            input=text.encode("utf-8"),
            check=True,
        )

        with open(wav_path, "rb") as f:
            audio_data = f.read()

        os.remove(wav_path)

        # Yield audio as a single raw frame
        frame = AudioRawFrame(audio_data, sample_rate=self.sample_rate, num_channels=1)
        if not hasattr(frame, "pts"):
            # Monotonic timestamp in ms
            frame.pts = int(time.time() * 1000)

        if not hasattr(frame, "id"):
            # Unique integer ID
            frame.id = uuid.uuid4().int & ((1 << 32) - 1)

        if not hasattr(frame, "transport_destination"):
            frame.transport_destination = None
        yield frame
        yield EndFrame()
