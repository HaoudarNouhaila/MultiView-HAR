"""Tests of the download helpers (src/multiview_har/data.py). None of them uses the network.

- Unit tests: SHA-256 computation, checksum verification, safe extraction (synthetic files).
- Pipeline tests: download_uci_har() with the network call replaced by a local function
  (monkeypatch), to check the checksums, the nested extraction and the idempotence.
"""

import hashlib
import shutil
import zipfile

import numpy as np
import pytest

import multiview_har.data as data_module
from multiview_har.data import (
    ARCHIVE_NAME,
    DEFAULT_RAW_DIR,
    download_uci_har,
    is_dataset_complete,
    load_split,
    safe_extract,
    sha256_of_file,
    verify_sha256,
)

LOCAL_ARCHIVE = DEFAULT_RAW_DIR / ARCHIVE_NAME  # archive downloaded in Phase 1.1 (not versioned)

requires_local_archive = pytest.mark.skipif(
    not LOCAL_ARCHIVE.exists(), reason=f"local archive not found: {LOCAL_ARCHIVE}"
)


def make_zip(path, members):
    """Create a zip file containing {member_name: content_bytes}."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


# --- SHA-256 ---------------------------------------------------------------------------------


def test_sha256_of_known_content(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    # Standard test vector of the SHA-256 specification: SHA-256("abc").
    assert sha256_of_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_sha256_is_the_same_when_read_in_chunks(tmp_path):
    content = np.random.default_rng(0).bytes(10_000)
    path = tmp_path / "random.bin"
    path.write_bytes(content)
    # 10 000 bytes read 7 bytes at a time must give the hash of the whole content.
    assert sha256_of_file(path, chunk_size=7) == hashlib.sha256(content).hexdigest()


def test_verify_sha256_rejects_a_wrong_fingerprint(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sha256(path, "0" * 64)


# --- Safe extraction -------------------------------------------------------------------------


def test_safe_extract_skips_macos_metadata(tmp_path):
    archive_path = make_zip(tmp_path / "a.zip", {
        "data/file.txt": b"useful",
        "__MACOSX/data/._file.txt": b"metadata",
        "data/.DS_Store": b"metadata",
    })
    out = tmp_path / "out"
    with zipfile.ZipFile(archive_path) as archive:
        n_files = safe_extract(archive, out)

    assert n_files == 1
    assert (out / "data" / "file.txt").read_bytes() == b"useful"
    assert not (out / "__MACOSX").exists()
    assert not (out / "data" / ".DS_Store").exists()


def test_safe_extract_rejects_path_traversal(tmp_path):
    archive_path = make_zip(tmp_path / "evil.zip", {"../evil.txt": b"outside"})
    out = tmp_path / "out"
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError, match="unsafe path"):
            safe_extract(archive, out)
    assert not (tmp_path / "evil.txt").exists()


# --- Full pipeline, network replaced by a local function --------------------------------------


def test_corrupted_download_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, "_download", lambda url, destination: destination.write_bytes(b"not a zip"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_uci_har(raw_dir=tmp_path, verbose=False)


@requires_local_archive
def test_download_pipeline_and_idempotence(tmp_path, monkeypatch):
    calls = []

    def fake_download(url, destination):
        calls.append(url)
        shutil.copyfile(LOCAL_ARCHIVE, destination)  # same bytes as the official download

    monkeypatch.setattr(data_module, "_download", fake_download)

    # First call: "download", verify both fingerprints, extract.
    root = download_uci_har(raw_dir=tmp_path, verbose=False)
    assert len(calls) == 1
    assert is_dataset_complete(root)
    assert not (tmp_path / "__MACOSX").exists()
    assert load_split(root, "test")["acc"].shape == (2947, 128, 3)

    # Second call: everything is present and valid, so nothing is downloaded again.
    download_uci_har(raw_dir=tmp_path, verbose=False)
    assert len(calls) == 1
