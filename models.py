"""The two ANNs: an MLP on MFCC statistics and a 1D CNN over the log-mel spectrogram."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, n_in, n_cls, hidden=(512, 256), p=0.4):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p)]
            d = h
        layers.append(nn.Linear(d, n_cls))
        self.net = nn.Sequential(*layers)

    def forward(self, x):          # x: (batch, 160)
        return self.net(x)


class CNN1D(nn.Module):
    """Conv1d slides over TIME; the mel bands are the input channels."""
    def __init__(self, n_mels, n_cls, p=0.4):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o),
                                 nn.ReLU(), nn.MaxPool1d(2))
        self.features = nn.Sequential(block(n_mels, 128), block(128, 256),
                                      block(256, 256), block(256, 512))
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(1024, n_cls))

    def forward(self, x):          # x: (batch, n_mels, frames)
        h = self.features(x)
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)   # global avg + max pooling
        return self.head(h)


class CNN2D(nn.Module):
    """Treats the log-mel spectrogram as a 1-channel image (the classic approach for ESC-50)."""
    def __init__(self, n_cls, p=0.4):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(256, n_cls))

    def forward(self, x):          # x: (batch, 1, n_mels, frames)
        h = self.features(x).mean(2)                     # average over frequency
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)   # global avg + max over time
        return self.head(h)
