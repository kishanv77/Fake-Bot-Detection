"""
botlab.setup_data  --  one command that prepares everything the app's real-data mode needs.

    python -m botlab.setup_data

Downloads Cresci-2015 (232 MB) from the Bot Repository, checks it, converts it, then trains and
tests the models. Finished steps are skipped, so it can be run again after an interruption.
Everything is written to data/, which git ignores: it contains real people's account IDs and tweets.
"""
from __future__ import annotations

import hashlib
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from . import real_data, train

URL = "https://botometer.osome.iu.edu/bot-repository/datasets/cresci-2015/cresci-2015.csv.tar.gz"
SHA256 = "c6ee52e7feb96b7b071a625af563c5be8b793c4cfe900096a45029ad81d75fb6"
FILES = ["users.csv", "followers.csv", "friends.csv", "tweets.csv"]


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(raw: Path = real_data.RAW) -> None:
    """Download and unpack the raw files, unless they are already there."""
    archive = raw.parent / "cresci-2015.csv.tar.gz"
    raw.mkdir(parents=True, exist_ok=True)
    if not (archive.exists() and _sha256(archive) == SHA256):
        print("Downloading Cresci-2015 (232 MB)...", flush=True)
        part = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=60) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        if _sha256(part) != SHA256:
            raise RuntimeError(f"The download is incomplete or the file has changed. Delete {part} and try again.")
        part.replace(archive)
    print("Unpacking (1.1 GB)...", flush=True)
    with tarfile.open(archive) as t:
        t.extractall(raw, filter="data")
    for g in real_data.GROUPS:
        with zipfile.ZipFile(raw / f"{g}.csv.zip") as z:
            for name in FILES:                                # only the four files we need
                z.extract(name, raw / g)


def main() -> None:
    if not (real_data.PROCESSED / "tweet_times.npz").exists():
        if not all((real_data.RAW / g / f).exists() for g in real_data.GROUPS for f in FILES):
            fetch()
        print("Converting the data (about 1 minute)...", flush=True)
        real_data.build()
    real_data.verify(real_data.load())
    print("Data ready; all counts match.", flush=True)

    if not (train.OUT / "results.csv").exists():
        print("Training all detectors (about 15 minutes on a 16-thread laptop)...", flush=True)
        train.run()
    if not (train.OUT / "follow_only" / "results.csv").exists():
        print("Training the main GNNs without follower links (about 16 minutes)...", flush=True)
        train.run_shortcut()
    if not (train.OUT / "small_batch.csv").exists():
        print("Running the small-batch test (about 4 minutes)...", flush=True)
        train.run_small_batch()
    print("Done. Start the app with: python -m streamlit run app.py")


if __name__ == "__main__":
    main()
