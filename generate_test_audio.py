import numpy as np
import soundfile as sf

sr = 44100
t = np.linspace(0, 5, 5*sr)
y = 0.5 * np.sin(2 * np.pi * 440 * t) # 440Hz sine wave
# Add some noise
noise = 0.05 * np.random.randn(len(y))
y_noisy = y + noise

sf.write('test_audio.wav', y_noisy, sr)
print("Created test_audio.wav")
