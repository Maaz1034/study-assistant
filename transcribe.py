# Convert speech to text using faster-whisper
import os

# Hide the harmless symlink warning from huggingface_hub (must be set before the import below)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from pathlib import Path

import soundfile as sf
from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).parent
AUDIO_FILE = BASE_DIR / "test.wav"
TRANSCRIPT_FILE = BASE_DIR / "transcript.txt"
MODEL_SIZE = "small"                # options: tiny, base, small, medium
MODEL_DIR = r"D:\WhisperModels"     # where the model is stored
TARGET_RATE = 16000                 # Whisper expects 16 kHz audio

_model = None  # loaded once and reused


def get_model():
    """Load the Whisper model the first time it is needed, then reuse it."""
    global _model
    if _model is None:
        # int8 uses less memory and runs faster on CPU
        _model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            download_root=MODEL_DIR,
        )
    return _model


def load_audio(audio_path):
    """Load a WAV file as a float32 mono array. Other formats are passed as a path."""
    audio_path = str(audio_path)
    if not audio_path.lower().endswith(".wav"):
        return audio_path  # faster-whisper will decode it with PyAV

    data, rate = sf.read(audio_path, dtype="float32")

    # Convert stereo to mono by averaging the channels
    if data.ndim > 1:
        data = data.mean(axis=1)

    # Other sample rates would need resampling
    if rate != TARGET_RATE:
        return audio_path

    return data


def transcribe_audio(audio_path):
    """Return the text spoken in the given audio file."""
    audio = load_audio(audio_path)

    # vad_filter skips silent parts of the audio
    segments, info = get_model().transcribe(audio, beam_size=5, vad_filter=True)

    return " ".join(segment.text.strip() for segment in segments)


# This block runs only when the file is executed directly (quick test)
if __name__ == "__main__":
    text = transcribe_audio(AUDIO_FILE)
    TRANSCRIPT_FILE.write_text(text, encoding="utf-8")
    print(text)