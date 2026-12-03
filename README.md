# SoundMind (all 50 ESC-50 classes)

## Run it (Windows)
1. Install Python 3.10-3.12 from python.org. On the first screen tick "Add python.exe to PATH".
2. Right-click soundmind.zip > Extract All. Open the extracted `soundmind` folder.
3. Click the folder's address bar, type `cmd`, press Enter (a black window opens in that folder).
4. Run these one at a time:
       pip install -r requirements.txt
       python download_data.py
       python train.py
       python app.py

## Faster options
- Quick test run (no cross-validation): `python train.py --skip-cv`
- One model only: `python train.py --model cnn`   (mlp, cnn, cnn2d)
- CV on 1 fold only: `python train.py --cv-folds 1`
- Slow PC? Train on Google Colab (free GPU), then copy the `models` folder back here.

## Files
config.py (classes, settings) | features.py | dataset.py (augmentation) | models.py (MLP, 1D CNN, 2D CNN)
train.py (CV, plots, saves models/) | predict.py | app.py (demo)

## Notes
- Demo models are trained on folds 1-4; Mystery Challenge clips come from fold 5 (unseen).
- Uploads: use .wav for best results (mp3 may need ffmpeg).
- Live mic: if the model guesses in a quiet room, raise the Silence gate slider.
