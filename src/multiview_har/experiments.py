"""Registry of the experiments of Phases 6 to 10 and of their common training settings (protocol, sections 5-7).

Equal treatment of all trainable experiments:
- same fixed settings (AdamW, batch 64, at most 60 epochs, patience 10, gradient norm clipped at 1.0);
- same hyperparameter search: 4 configurations (learning rate x weight decay), one run each with SEARCH_SEED,
  selection on the validation macro-F1 (ties: first configuration of the grid);
- main runs of the selected configuration with MAIN_SEEDS (distinct from the search seed, so that the
  reported validation scores are not those used for the selection).
The VGS partitions follow the same procedure, each partition with its own search of the same budget
(option (a) of the protocol, section 5.4). Late fusion (E09, E10) is not trained: it combines the validation
probabilities of the mono-view models of the same seed.
"""

from dataclasses import dataclass

from torch import nn

from multiview_har.models import IntermediateFusionModel, SingleInputModel, VGSModel
from multiview_har.partitions import PARTITIONS

FIXED_SETTINGS = {"optimizer": "adamw", "batch_size": 64, "max_epochs": 60, "patience": 10, "grad_clip_norm": 1.0}
HYPERPARAMETER_GRID = [{"learning_rate": lr, "weight_decay": wd} for lr in (1e-3, 3e-4) for wd in (1e-4, 1e-2)]
SEARCH_SEED = 100
MAIN_SEEDS = (0, 1, 2)
LATE_FUSION_WEIGHTS = tuple(round(0.05 * k, 2) for k in range(21))  # weight of the accelerometer model
LAYOUT = {"cnn": "channel_major", "lstm": "time_major"}


@dataclass(frozen=True)
class Experiment:
    id: str
    phase: int
    architecture: str             # "cnn" | "lstm"
    strategy: str                 # "mono" | "early" | "intermediate" | "late" | "vgs"
    input_name: str               # input of torch_data.INPUTS ("" for late fusion)
    components: tuple[str, ...] = ()  # late fusion: (accelerometer model, gyroscope model)

    @property
    def trainable(self) -> bool:
        return self.strategy != "late"

    @property
    def layout(self) -> str:
        return LAYOUT[self.architecture]

    @property
    def kind(self) -> str:
        """Architecture type used for the cost calibration (same model shape -> same cost)."""
        return f"{self.strategy}-{self.architecture}" + ("-6ch" if self.strategy == "early" else "")

    def build(self) -> nn.Module:
        if self.strategy == "mono":
            return SingleInputModel(self.architecture, 3)
        if self.strategy == "early":
            return SingleInputModel(self.architecture, 6)
        if self.strategy == "intermediate":
            return IntermediateFusionModel(self.architecture)
        if self.strategy == "vgs":
            return VGSModel(self.architecture)
        raise ValueError(f"experiment {self.id} is not trainable")


def _registry() -> dict[str, Experiment]:
    experiments = [
        Experiment("E01", 6, "cnn", "mono", "acc"), Experiment("E02", 6, "cnn", "mono", "gyro"),
        Experiment("E03", 6, "lstm", "mono", "acc"), Experiment("E04", 6, "lstm", "mono", "gyro"),
        Experiment("E05", 7, "cnn", "early", "early_fusion"), Experiment("E06", 7, "lstm", "early", "early_fusion"),
        Experiment("E07", 8, "cnn", "intermediate", "two_views"), Experiment("E08", 8, "lstm", "intermediate", "two_views"),
        Experiment("E09", 9, "cnn", "late", "", ("E01", "E02")), Experiment("E10", 9, "lstm", "late", "", ("E03", "E04")),
    ]
    experiments += [Experiment(f"VGS-{arch.upper()}-{pid}", 10, arch, "vgs", pid) for arch in ("cnn", "lstm") for pid in PARTITIONS]
    return {e.id: e for e in experiments}


EXPERIMENTS = _registry()
