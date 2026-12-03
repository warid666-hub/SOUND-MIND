"""Build the feature cache from ESC-50 (original clips + augmented copies)."""
import numpy as np
import pandas as pd
import librosa
import config as C
from features import load_audio, normalise, log_mel, fix_length


def augment(y, rng):
    """Random time shift, optional pitch shift, optional background noise."""
    y = np.roll(y, int(rng.integers(-C.SR, C.SR)))
    if rng.random() < 0.5:
        y = librosa.effects.pitch_shift(y, sr=C.SR, n_steps=float(rng.uniform(-2, 2)))
    if rng.random() < 0.5:
        snr_db = rng.uniform(10, 30)
        power = np.mean(y ** 2) + 1e-12
        y = y + rng.normal(0, np.sqrt(power / 10 ** (snr_db / 10)), len(y))
    return fix_length(y.astype(np.float32))


def build_cache(n_aug=C.N_AUG, seed=0):
    rng = np.random.default_rng(seed)
    meta = pd.read_csv(C.META)
    meta = meta[meta.category.isin(C.CLASSES)].reset_index(drop=True)
    mels, labels, folds, augs = [], [], [], []
    for i, row in meta.iterrows():
        y = load_audio(C.AUDIO_DIR / row.filename)
        label = C.CLASSES.index(row.category)
        variants = [(y, 0)] + [(augment(y, rng), 1) for _ in range(n_aug)]
        for yy, is_aug in variants:
            mels.append(log_mel(normalise(yy)))
            labels.append(label); folds.append(row.fold); augs.append(is_aug)
        if (i + 1) % 25 == 0:
            print(f"  processed {i + 1}/{len(meta)} clips")
    C.CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(C.CACHE, mel=np.stack(mels).astype(np.float16), y=np.array(labels),
                        fold=np.array(folds), aug=np.array(augs))
    print(f"Saved {len(labels)} samples to {C.CACHE}")


def load_cache():
    if not C.CACHE.exists():
        print("Building feature cache (one-time, a few minutes)...")
        build_cache()
    d = np.load(C.CACHE)
    return d["mel"].astype(np.float32), d["y"], d["fold"], d["aug"]


if __name__ == "__main__":
    build_cache()
