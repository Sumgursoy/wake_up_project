"""Mikrofon test scripti: 5 saniye dinle, enerji seviyesini goster."""
import numpy as np
import pyaudio
import time

SAMPLE_RATE = 16000
CHUNK = 1024
DURATION = 5  # saniye

pa = pyaudio.PyAudio()
stream = pa.open(
    format=pyaudio.paFloat32,
    channels=1,
    rate=SAMPLE_RATE,
    input=True,
    frames_per_buffer=CHUNK,
)

print(f"Mikrofon {DURATION} saniye dinleniyor... Konusun!")
print("-" * 50)

start = time.time()
max_energy = 0.0
while time.time() - start < DURATION:
    raw = stream.read(CHUNK, exception_on_overflow=False)
    data = np.frombuffer(raw, dtype=np.float32)
    energy = np.sqrt(np.mean(data ** 2))
    max_energy = max(max_energy, energy)

    bar_len = int(min(energy * 500, 40))
    bar = "#" * bar_len
    print(f"  Enerji: {energy:.6f}  |{bar}", flush=True)

stream.stop_stream()
stream.close()
pa.terminate()

print("-" * 50)
print(f"Maksimum enerji: {max_energy:.6f}")
print(f"Onerilen ENERGY_THRESH: {max_energy * 0.1:.6f}")
