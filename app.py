import librosa
import matplotlib.pyplot as plt

y, sr= librosa.load("00/1100.mp3", sr=None)
print(f"Sample rate: {sr}")

plt.plot(y)
plt.title("Waveform of 00/1100.mp3")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.show()

import numpy as np
import librosa.display
S=librosa.stft(y)
S_mag=np.abs(S)
S_db=librosa.amplitude_to_db(S_mag, ref=np.max)
plt.figure(figsize=(10,4))
librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz')
plt.colorbar(label='dB')
plt.title('Spectrogram (dB)')
plt.show()g