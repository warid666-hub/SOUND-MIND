# SoundMind

A desktop app that teaches a neural network to recognise **50 everyday sounds** (siren, dog bark, rain, glass breaking and more), from a live microphone or an audio file, and shows its working: waveform, spectrogram, confidence and prediction history.

Built for the *Artificial Neural Networks* course at SZABIST Hyderabad.

![Listen tab](docs/listen.png)

## Features
- Live microphone input or uploaded audio file
- Live waveform, log-mel spectrogram, top-3 predictions, confidence distribution
- Graph of how predictions change over time
- Alerts for chosen sounds (for example a siren) above a confidence threshold
- **Mystery game:** compete against the network on clips it never saw during training, with a scoreboard
- **Training lab:** model comparison, learning curves and confusion matrix
- Three models: MLP, 1D CNN, 2D CNN (PyTorch)

![Mystery game](docs/mystery.png)

## How it works
```
Microphone / file -> pre-processing (mono, 22.05 kHz, 5 s, normalise)
                  -> log-mel spectrogram (64 x 216)  |  MFCC statistics (160)
                  -> MLP  |  1D CNN  |  2D CNN
                  -> class + confidence
```
- **Dataset:** [ESC-50](https://github.com/karoldvl/ESC-50), 2,000 five-second clips, 50 classes, 5 folds
- **Augmentation:** time shift, speed/pitch change, added noise, and SpecAugment-style masking
- **Training:** cross-entropy with label smoothing, AdamW, cosine learning-rate schedule
- **Evaluation:** official ESC-50 folds. Demo models are trained on folds 1-4 and tested on the unseen fold 5 (400 clips)

## Results (held-out fold 5)
| Model | Accuracy |
|---|---|
| MLP (MFCC statistics) | 57.7% |
| 1D CNN (log-mel) | 71.5% |
| 2D CNN (log-mel) | TBD |
| Random guessing | 2.0% |

These come from a single held-out fold, not a full 5-fold average. Add your cross-validation results here once you have them.

## Setup
Requires Python 3.10 to 3.12.

```bash
pip install -r requirements.txt
```

**Run the app** (trained models are included in `models/`):
```bash
python app.py
```

**Mystery game** needs the ESC-50 audio. Download ESC-50 and place it at `data/ESC-50-master/` (so that `data/ESC-50-master/audio/` and `data/ESC-50-master/meta/esc50.csv` exist), or run `python download_data.py`.

**Train the models yourself:**
```bash
python train.py                # all models + 5-fold cross-validation
python train.py --skip-cv      # quicker, no cross-validation
```

## Project structure
| File | Purpose |
|---|---|
| `config.py` | classes and settings |
| `features.py` | audio loading, log-mel and MFCC features |
| `dataset.py` | augmentation and feature cache |
| `models.py` | MLP, 1D CNN, 2D CNN |
| `train.py` | training, cross-validation, plots |
| `predict.py` | loads a model and returns probabilities |
| `app.py` | the desktop application |

## Limitations
- Compact networks trained from scratch on 2,000 short clips
- ESC-50 clips are cleaner than real microphone recordings
- One label per five-second window (no overlapping sounds)

## Future work
Fine-tuning on real microphone recordings, pre-trained audio models, attention, and running on a phone for always-on alerts.

## Team
Muhammad Warid Ali and Asawer Yaseen, SZABIST Hyderabad (BSAI).

## References
- K. J. Piczak, "ESC: Dataset for environmental sound classification," ACM MM, 2015.
- Z. Zhang et al., "Attention based convolutional recurrent neural network for environmental sound classification," Neurocomputing, 2021.
- A. Guzhov et al., "ESResNet: Environmental sound classification based on visual domain models," ICPR, 2021.
- Y. Gong, Y.-A. Chung, J. Glass, "AST: Audio Spectrogram Transformer," Interspeech, 2021.
- B. Elizalde et al., "CLAP: Learning audio concepts from natural language supervision," ICASSP, 2023.
- S. Chen et al., "BEATs: Audio pre-training with acoustic tokenizers," ICML, 2023.

## License
Code: MIT (add a LICENSE file on GitHub). The ESC-50 dataset has its own license, see the [ESC-50 repository](https://github.com/karoldvl/ESC-50).
