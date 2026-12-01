"""Download and loading of the UCI HAR dataset (Inertial Signals).

Download: official archive, SHA-256 integrity checks, safe extraction (see download_uci_har).

Scope of Phase 1 loading: read the files faithfully.
- signal values are kept as float64, exactly as parsed from the text files;
- activity labels keep their official ids 1..6;
- subject ids keep their official values 1..30.
Conversion to float32, label encoding (0..5), normalisation and the validation split belong to Phase 3.

Tensor convention ("channels last"): a view has shape (n_windows, n_timesteps, n_channels),
and X[i, t, c] is the value of channel c at time step t of window i.
"""

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# --- Dataset constants (verified on the downloaded files in Phase 1.1) -------------------------

DATASET_DIRNAME = "UCI HAR Dataset"
SPLITS = ("train", "test")
WINDOW_LENGTH = 128  # time steps per window (2.56 s at 50 Hz)
SAMPLING_RATE_HZ = 50  # documented in the dataset README (not verifiable from the files alone)

# Official activity ids, as in activity_labels.txt.
ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}

# The two views of the main experiments.
# The order of the signals defines the order of the channels in the last axis: 0 = x, 1 = y, 2 = z.
VIEWS = {
    "acc": ("total_acc_x", "total_acc_y", "total_acc_z"),  # accelerometer, unit: g
    "gyro": ("body_gyro_x", "body_gyro_y", "body_gyro_z"),  # gyroscope, unit: rad/s
}
BODY_ACC_SIGNALS = ("body_acc_x", "body_acc_y", "body_acc_z")  # complementary experiment only

# Default location of the extracted dataset, valid for the editable install of this project
# (src/multiview_har/data.py -> parents[2] is the project root), locally and on Colab.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_DATASET_ROOT = DEFAULT_RAW_DIR / DATASET_DIRNAME

# Official source and integrity references (download of 2026-12-01, Phase 1.1).
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
)
ARCHIVE_NAME = "human+activity+recognition+using+smartphones.zip"  # outer archive (as downloaded)
INNER_ARCHIVE_NAME = "UCI HAR Dataset.zip"  # archive stored inside the outer archive
ARCHIVE_SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
INNER_ARCHIVE_SHA256 = "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0"


# --- Paths ------------------------------------------------------------------------------------


def _check_split(split: str) -> None:
    """Fail early on a typo such as 'Train' or 'val' (the official dataset only has train and test)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def signal_file_path(root: Path, split: str, signal: str) -> Path:
    """Path of one Inertial Signals file.

    Example: signal_file_path(root, "train", "total_acc_x")
             -> <root>/train/Inertial Signals/total_acc_x_train.txt
    """
    _check_split(split)
    return Path(root) / split / "Inertial Signals" / f"{signal}_{split}.txt"


# --- Loading ----------------------------------------------------------------------------------


def load_signal_file(path: Path) -> np.ndarray:
    """Load one signal file: one row per window, one column per time step.

    Input : a text file with n_windows lines of WINDOW_LENGTH numbers separated by spaces.
    Output: array of shape (n_windows, WINDOW_LENGTH), dtype float64.
    """
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != WINDOW_LENGTH:
        raise ValueError(f"{path}: expected shape (n_windows, {WINDOW_LENGTH}), got {values.shape}")
    return values


def load_view(root: Path, split: str, signals: tuple[str, ...]) -> np.ndarray:
    """Load several signals of one split and stack them as channels.

    Input : the names of C signals (for example the 3 axes of one sensor).
    Each file gives an array of shape (n_windows, WINDOW_LENGTH).
    Output: array of shape (n_windows, WINDOW_LENGTH, C), dtype float64,
            where channel c comes from signals[c].
    """
    arrays = [load_signal_file(signal_file_path(root, split, signal)) for signal in signals]

    shapes = {array.shape for array in arrays}
    if len(shapes) != 1:
        raise ValueError(f"signals {signals} of split {split!r} have different shapes: {shapes}")

    # Each array is (N, T); stacking along a NEW last axis gives (N, T, C).
    return np.stack(arrays, axis=-1)


def load_labels(root: Path, split: str) -> np.ndarray:
    """Activity label of each window: shape (n_windows,), dtype int64, official ids 1..6."""
    _check_split(split)
    labels = np.loadtxt(Path(root) / split / f"y_{split}.txt", dtype=np.int64)
    unexpected = set(np.unique(labels)) - set(ACTIVITY_LABELS)
    if labels.ndim != 1 or unexpected:
        raise ValueError(f"y_{split}.txt: expected a 1D array of ids in 1..6, "
                         f"got shape {labels.shape} and unexpected ids {sorted(unexpected)}")
    return labels


def load_subjects(root: Path, split: str) -> np.ndarray:
    """Subject id of each window: shape (n_windows,), dtype int64, official ids 1..30."""
    _check_split(split)
    subjects = np.loadtxt(Path(root) / split / f"subject_{split}.txt", dtype=np.int64)
    if subjects.ndim != 1 or subjects.min() < 1 or subjects.max() > 30:
        raise ValueError(f"subject_{split}.txt: expected a 1D array of ids in 1..30, "
                         f"got shape {subjects.shape}, range [{subjects.min()}, {subjects.max()}]")
    return subjects


def load_split(root: Path, split: str) -> dict[str, np.ndarray]:
    """Load everything needed for one official split, aligned on the first axis (row i = window i).

    Output: {"acc":      (N, 128, 3) float64,
             "gyro":     (N, 128, 3) float64,
             "labels":   (N,)        int64, ids 1..6,
             "subjects": (N,)        int64, ids 1..30}
    """
    data = {name: load_view(root, split, signals) for name, signals in VIEWS.items()}
    data["labels"] = load_labels(root, split)
    data["subjects"] = load_subjects(root, split)

    n_windows = {name: array.shape[0] for name, array in data.items()}
    if len(set(n_windows.values())) != 1:
        raise ValueError(f"split {split!r}: arrays are not aligned, number of windows = {n_windows}")
    return data


# --- Download ---------------------------------------------------------------------------------


def sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 fingerprint of a file, as 64 hexadecimal characters.

    The file is read in chunks (1 MiB by default), so memory use stays small whatever its size.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    """Raise ValueError if the SHA-256 fingerprint of the file differs from the expected one."""
    actual = sha256_of_file(path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}:\n  expected {expected}\n  actual   {actual}\n"
            "The file is corrupted, incomplete or different from the reference version. "
            "Delete it, or call download_uci_har(force=True) to download it again."
        )


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> int:
    """Extract an archive member by member, refusing any path that would leave `destination`.

    macOS metadata (`__MACOSX/` folders and `.DS_Store` files) is skipped.
    Returns the number of extracted files.
    """
    destination = Path(destination).resolve()
    n_files = 0
    for member in archive.infolist():
        name = member.filename
        if name.startswith("__MACOSX/") or Path(name).name == ".DS_Store":
            continue
        target = (destination / name).resolve()
        if not target.is_relative_to(destination):  # e.g. "../evil.txt" or an absolute path
            raise ValueError(f"unsafe path in archive: {name!r}")
        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, open(target, "wb") as sink:
            shutil.copyfileobj(source, sink)
        n_files += 1
    return n_files


def required_dataset_files() -> list[str]:
    """Relative paths of the files this project needs inside the dataset folder (24 files)."""
    signals = [*VIEWS["acc"], *VIEWS["gyro"], *BODY_ACC_SIGNALS]
    files = ["README.txt", "activity_labels.txt"]
    for split in SPLITS:
        files += [f"{split}/y_{split}.txt", f"{split}/subject_{split}.txt"]
        files += [f"{split}/Inertial Signals/{signal}_{split}.txt" for signal in signals]
    return files


def is_dataset_complete(root: Path) -> bool:
    """True if every required file exists in the extracted dataset folder."""
    return all((Path(root) / relative).is_file() for relative in required_dataset_files())


def _download(url: str, destination: Path) -> None:
    """Stream `url` to `destination` through a temporary '.part' file (no half-written final file)."""
    partial = destination.with_name(destination.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as sink:
        shutil.copyfileobj(response, sink, length=1 << 20)
    partial.replace(destination)


def download_uci_har(raw_dir: Path = DEFAULT_RAW_DIR, force: bool = False, verbose: bool = True) -> Path:
    """Download, verify and extract UCI HAR. Return the dataset root (<raw_dir>/UCI HAR Dataset).

    Steps (each one is skipped when its result is already present and valid, unless force=True):
    1. download the official archive into raw_dir;
    2. check its SHA-256 against the reference fingerprint;
    3. extract the inner archive 'UCI HAR Dataset.zip' and check its SHA-256;
    4. extract the dataset files safely (no path outside raw_dir, no macOS metadata).
    """
    log = print if verbose else (lambda *args, **kwargs: None)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / ARCHIVE_NAME
    inner_path = raw_dir / INNER_ARCHIVE_NAME
    dataset_root = raw_dir / DATASET_DIRNAME

    # 1-2. Outer archive
    if force or not archive_path.exists():
        log(f"Downloading {DATASET_URL} ...")
        _download(DATASET_URL, archive_path)
    else:
        log(f"Archive already present: {archive_path.name}")
    verify_sha256(archive_path, ARCHIVE_SHA256)
    log(f"SHA-256 OK: {archive_path.name} ({archive_path.stat().st_size:,} bytes)")

    # 3. Inner archive
    if force or not inner_path.exists():
        with zipfile.ZipFile(archive_path) as outer:
            if INNER_ARCHIVE_NAME not in outer.namelist():
                raise ValueError(f"{INNER_ARCHIVE_NAME!r} not found in {archive_path.name}")
            outer.extract(INNER_ARCHIVE_NAME, raw_dir)
    verify_sha256(inner_path, INNER_ARCHIVE_SHA256)
    log(f"SHA-256 OK: {inner_path.name}")

    # 4. Dataset files
    if force or not is_dataset_complete(dataset_root):
        with zipfile.ZipFile(inner_path) as inner:
            n_files = safe_extract(inner, raw_dir)
        log(f"Extracted {n_files} files into {dataset_root}")
    else:
        log(f"Dataset already extracted: {dataset_root}")

    if not is_dataset_complete(dataset_root):
        missing = [f for f in required_dataset_files() if not (dataset_root / f).is_file()]
        raise FileNotFoundError(f"dataset incomplete after extraction, missing: {missing}")
    return dataset_root
