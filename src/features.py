import numpy as np
import librosa


def extract_mfcc_embedding(file_path, sr=22050, n_mfcc=40, duration=100):
    y, sr = librosa.load(file_path, sr=sr, mono=True, duration=duration)

    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc
    )

    delta = librosa.feature.delta(mfcc)

    delta2 = librosa.feature.delta(mfcc, order=2)

    features = np.vstack([mfcc, delta, delta2])

    mean = np.mean(features, axis=1)

    std = np.std(features, axis=1)

    embedding = np.concatenate([mean, std])

    return embedding.astype("float32")
