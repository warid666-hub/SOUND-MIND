"""Central settings for SoundMind."""
from pathlib import Path

ROOT = Path(__file__).parent
ESC_DIR = ROOT / "data" / "ESC-50-master"
AUDIO_DIR = ESC_DIR / "audio"
META = ESC_DIR / "meta" / "esc50.csv"
CACHE = ROOT / "cache" / "features.npz"
MODELS_DIR = ROOT / "models"

# All 50 ESC-50 classes, in the dataset's official order (target 0..49)
CLASSES = [
    "dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow",
    "rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds", "water_drops", "wind", "pouring_water", "toilet_flush", "thunderstorm",
    "crying_baby", "sneezing", "clapping", "breathing", "coughing", "footsteps", "laughing", "brushing_teeth", "snoring", "drinking_sipping",
    "door_wood_knock", "mouse_click", "keyboard_typing", "door_wood_creaks", "can_opening", "washing_machine", "vacuum_cleaner", "clock_alarm", "clock_tick", "glass_breaking",
    "helicopter", "chainsaw", "siren", "car_horn", "engine", "train", "church_bells", "airplane", "fireworks", "hand_saw",
]

# Audio / feature settings
SR = 22050            # sample rate everything is resampled to
DURATION = 5          # seconds per clip (ESC-50 clips are 5 s)
N_SAMPLES = SR * DURATION
N_FFT = 1024
HOP = 512
N_MELS = 64
N_MFCC = 40

# Training
N_AUG = 3             # augmented copies per training clip
DEMO_FOLD = 5         # fold held out from the demo model (used for Mystery Challenge)
ALERT_DEFAULT = ["siren", "glass_breaking", "crying_baby", "fireworks"]
