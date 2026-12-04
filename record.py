# Record audio from the laptop microphone and save it as a WAV file
import sounddevice as sd
import soundfile as sf

DURATION = 10         # recording length in seconds
SAMPLE_RATE = 16000    # 16 kHz is enough for speech
OUTPUT_FILE = "test.wav"

input("Press Enter to start recording...")
print(f"Recording for {DURATION} seconds. Speak now...")

# Start recording with a single (mono) channel
audio = sd.rec(DURATION * SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1)
sd.wait()  # wait until the recording is finished

# Save the recorded audio to disk
sf.write(OUTPUT_FILE, audio, SAMPLE_RATE)
print(f"Saved: {OUTPUT_FILE}")