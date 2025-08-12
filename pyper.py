# import piper

# # Point to the ONNX model (Piper automatically finds the .json in the same folder)
# tts = piper.PiperVoice.load("./models/en_US-amy-medium.onnx")

# with open("out.wav", "wb") as f:
#     tts.synthesize("Hello, this is Piper speaking.", f)

import piper
import sounddevice as sd
import numpy as np
import io
import wave

# Load the ONNX model
tts = piper.PiperVoice.load("./models/en_US-amy-medium.onnx")

# Create an in-memory buffer
buffer = io.BytesIO()

# Create a Wave_write object in memory
with wave.open(buffer, "wb") as wav_file:
    wav_file.setnchannels(1)  # Piper outputs mono audio
    wav_file.setsampwidth(2)  # 16-bit PCM
    wav_file.setframerate(tts.config.sample_rate)

    # Synthesize audio directly into the wave object
    tts.synthesize_wav("Hello, this is Piper speaking.", wav_file)

# Go back to start of buffer
buffer.seek(0)

# Read back audio for playback
with wave.open(buffer, "rb") as wf:
    pcm_data = wf.readframes(wf.getnframes())

# Convert PCM to numpy and play
audio_np = np.frombuffer(pcm_data, dtype=np.int16)
sd.play(audio_np, samplerate=tts.config.sample_rate)
sd.wait()

