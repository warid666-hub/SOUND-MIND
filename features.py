"""Audio loading and feature extraction (log-mel spectrogram and MFCC vector)."""
import numpy as np
import librosa
import config as C


def fix_length(y, n=C.N_SAMPLES):
    """Trim or zero-pad to exactly n samples."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) > n:
        y = y[:n]
    elif len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y


def normalise(y):
    """Peak-normalise so loud and quiet recordings look alike."""
    return y / (np.max(np.abs(y)) + 1e-9)


def load_audio(path):
    y, _ = librosa.load(str(path), sr=C.SR, mono=True)
    return fix_length(y)


def log_mel(y):
    """(N_MELS, frames) log-mel spectrogram in dB, range about [-80, 0]."""
    S = librosa.feature.melspectrogram(
        y=y, sr=C.SR, n_fft=C.N_FFT, hop_length=C.HOP, n_mels=C.N_MELS)
    return librosa.power_to_db(S, ref=np.max, top_db=80.0).astype(np.float32)


def mfcc_vector(mel_db):
    """160-number summary for the MLP: mean/std of 40 MFCCs and their deltas."""
    m = librosa.feature.mfcc(S=mel_db, n_mfcc=C.N_MFCC)
    d = librosa.feature.delta(m)
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype(np.float32)
