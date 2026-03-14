import os
import pickle
import librosa
import numpy as np
from scipy.ndimage import maximum_filter

SONG_DIR = "00"

def extract_peaks(y, sr):
    S = np.abs(librosa.stft(y))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    peaks = S_db == maximum_filter(S_db, size=20)
    return np.where(peaks)

def make_hashes(freqs, times, fan_out=5):
    hashes = []
    for i in range(len(freqs)):
        for j in range(1, fan_out):
            if i + j < len(freqs):
                f1, f2 = freqs[i], freqs[i + j]
                dt = times[i + j] - times[i]
                hashes.append((f1, f2, dt))
    return hashes

fingerprint_db = {}
feature_db = {}

for file in os.listdir(SONG_DIR):
    path = os.path.join(SONG_DIR, file)
    y, sr = librosa.load(path, sr=None)

    freqs, times = extract_peaks(y, sr)
    hashes = make_hashes(freqs, times)

    for h in hashes:
        fingerprint_db.setdefault(h, []).append(file)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    feature_db[file] = np.mean(mfcc, axis=1)

with open("fingerprints.pkl", "wb") as f:
    pickle.dump(fingerprint_db, f)

with open("features.pkl", "wb") as f:
    pickle.dump(feature_db, f)

print("Indexing complete")
