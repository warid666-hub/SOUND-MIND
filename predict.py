"""Load a trained checkpoint and turn a log-mel spectrogram into class probabilities."""
import numpy as np
import torch
import config as C
from features import mfcc_vector
from models import MLP, CNN1D, CNN2D


class Predictor:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.kind, self.classes = ck["kind"], ck["classes"]
        n = len(self.classes)
        if self.kind == "mlp":
            self.model = MLP(ck["n_in"], n)
            self.mean, self.std = ck["mean"].numpy(), ck["std"].numpy()
        elif self.kind == "cnn":
            self.model = CNN1D(C.N_MELS, n)
        else:
            self.model = CNN2D(n)
        self.model.load_state_dict(ck["state"])
        self.model.eval()

    @torch.no_grad()
    def predict_mel(self, mel):
        if self.kind == "mlp":
            x = ((mfcc_vector(mel) - self.mean) / self.std)[None]
        elif self.kind == "cnn":
            x = ((mel + 40) / 40)[None]
        else:
            x = ((mel + 40) / 40)[None, None]
        logits = self.model(torch.from_numpy(x.astype(np.float32)))
        return torch.softmax(logits, dim=1)[0].numpy()
