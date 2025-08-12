import numpy as np
import io
import soundfile as sf
from faster_whisper import WhisperModel

from pipecat.frames.frames import TranscriptionFrame, AudioRawFrame
from pipecat.processors.frame_processor import FrameProcessor

class LocalFasterWhisperSTTService(FrameProcessor):
    def __init__(self, model_size="small", device="cpu", **kwargs):
        super().__init__(**kwargs)
        self.model = WhisperModel(model_size, device=device)

    async def process_frame(self, frame):
        # ✅ Always pass non-audio frames forward immediately
        if not isinstance(frame, AudioRawFrame):
            await self.push_frame(frame)
            return

        try:
            # Convert to float32 audio
            audio_data = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32) / 32768.0

            buf = io.BytesIO()
            sf.write(buf, audio_data, frame.sample_rate, format="WAV")
            buf.seek(0)

            segments, _ = self.model.transcribe(buf, beam_size=5)
            text = " ".join(seg.text.strip() for seg in segments)

            if text.strip():
                await self.push_frame(TranscriptionFrame(text=text, source=self))

        except Exception as e:
            self.logger.error(f"LocalFasterWhisperSTTService error: {e}")
