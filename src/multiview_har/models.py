"""Architectures of the experiments E01-E10 and of the Variable Grouping Study (Phases 6 to 10).

Building blocks (same for every experiment of a family):
- CNN encoder: 3 blocks [Conv1d(kernel 7, padding 3) -> BatchNorm1d -> ReLU -> MaxPool1d(2)], 64 channels.
  Input (B, C, 128); temporal output (B, 64, 16). Receptive field of one output step: 50 samples (1 s),
  about one gait cycle (Phase 2.2: step = 28 samples, cycle = 57 samples); global average pooling over time
  makes the representation independent of the position of the patterns in the window.
- LSTM encoder: unidirectional LSTM, hidden size 64, batch_first. Input (B, 128, C); temporal output
  (B, 128, 64); vector summary: hidden state of the last time step of the top layer.
- Classifier: Dropout(0.3) -> Linear(d, 6).
Models take the views of a batch as positional arguments and return logits (B, 6).
"""

import torch
from torch import nn

N_CLASSES = 6
WIDTH = 64            # channels of the CNN encoder, hidden size of the LSTM encoder
KERNEL = 7
CNN_BLOCKS = 3
LSTM_LAYERS = 2
LSTM_DROPOUT = 0.2    # between stacked LSTM layers
HEAD_DROPOUT = 0.3


class CNNEncoder(nn.Module):
    """(B, C, 128) -> temporal map (B, 64, 16); `pool` gives the vector (B, 64) by averaging over time."""

    def __init__(self, in_channels: int, blocks: int = CNN_BLOCKS, width: int = WIDTH, kernel: int = KERNEL):
        super().__init__()
        layers, channels = [], in_channels
        for _ in range(blocks):
            layers += [nn.Conv1d(channels, width, kernel, padding=kernel // 2), nn.BatchNorm1d(width), nn.ReLU(),
                       nn.MaxPool1d(2)]
            channels = width
        self.network = nn.Sequential(*layers)
        self.output_size = width

    def forward(self, x):
        return self.network(x)

    @staticmethod
    def pool(sequence):
        return sequence.mean(dim=-1)


class LSTMEncoder(nn.Module):
    """(B, 128, C) -> temporal output (B, 128, 64); `pool` keeps the last time step (B, 64)."""

    def __init__(self, in_channels: int, layers: int = LSTM_LAYERS, hidden: int = WIDTH):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden, num_layers=layers, batch_first=True,
                            dropout=LSTM_DROPOUT if layers > 1 else 0.0)
        self.output_size = hidden

    def forward(self, x):
        output, _ = self.lstm(x)
        return output

    @staticmethod
    def pool(sequence):
        return sequence[:, -1, :]


ENCODERS = {"cnn": CNNEncoder, "lstm": LSTMEncoder}


def classifier(in_features: int) -> nn.Sequential:
    return nn.Sequential(nn.Dropout(HEAD_DROPOUT), nn.Linear(in_features, N_CLASSES))


class SingleInputModel(nn.Module):
    """Mono-view models (E01-E04: 3 channels) and early fusion (E05-E06: 6 channels concatenated)."""

    def __init__(self, architecture: str, in_channels: int):
        super().__init__()
        self.encoder = ENCODERS[architecture](in_channels)
        self.head = classifier(self.encoder.output_size)

    def forward(self, x):
        return self.head(self.encoder.pool(self.encoder(x)))


class IntermediateFusionModel(nn.Module):
    """E07-E08: one encoder per view, concatenation of the two vectors, common classifier."""

    def __init__(self, architecture: str, in_channels: tuple[int, int] = (3, 3)):
        super().__init__()
        self.encoders = nn.ModuleList(ENCODERS[architecture](c) for c in in_channels)
        self.head = classifier(sum(e.output_size for e in self.encoders))

    def forward(self, view_1, view_2):
        vectors = [encoder.pool(encoder(view)) for encoder, view in zip(self.encoders, (view_1, view_2))]
        return self.head(torch.cat(vectors, dim=1))


class VGSModel(nn.Module):
    """Variable Grouping Study (protocol, section 5.2): view-specific encoders E1 and E2 producing temporal
    representations, concatenated on the channel / feature axis, then a shared encoder S and a classifier.

    - CNN: E1, E2 = CNN encoders (B, 64, 16); concatenation (B, 128, 16); S = Conv1d(128 -> 64, kernel 3)
      -> BatchNorm -> ReLU -> average over time (B, 64).
    - LSTM: E1, E2 = one-layer LSTMs (B, 128, 64); concatenation (B, 128, 128); S = one-layer LSTM (hidden 64)
      -> last time step (B, 64).
    Every partition has two views of 3 variables: the number of parameters is the same for the 10 partitions.
    """

    def __init__(self, architecture: str):
        super().__init__()
        self.architecture = architecture
        if architecture == "cnn":
            self.encoders = nn.ModuleList(CNNEncoder(3) for _ in range(2))
            self.shared = nn.Sequential(nn.Conv1d(2 * WIDTH, WIDTH, 3, padding=1), nn.BatchNorm1d(WIDTH), nn.ReLU())
        elif architecture == "lstm":
            self.encoders = nn.ModuleList(LSTMEncoder(3, layers=1) for _ in range(2))
            self.shared = nn.LSTM(2 * WIDTH, WIDTH, batch_first=True)
        else:
            raise ValueError(f"unknown architecture {architecture!r}")
        self.head = classifier(WIDTH)

    def forward(self, view_1, view_2):
        sequences = [encoder(view) for encoder, view in zip(self.encoders, (view_1, view_2))]
        if self.architecture == "cnn":
            return self.head(self.shared(torch.cat(sequences, dim=1)).mean(dim=-1))
        output, _ = self.shared(torch.cat(sequences, dim=2))
        return self.head(output[:, -1, :])
