"""Download and validate the official checksum-pinned Monash/AEMO series."""

import argparse
import hashlib
import logging
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .settings import ROOT, load_config
from .validation import CADENCE, validate_values

LOGGER = logging.getLogger(__name__)


def verify_archive(path: Path, expected_md5: str) -> None:
    """Check the publisher's MD5 for corruption; not a cryptographic trust assertion."""
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "md5").hexdigest()
    if actual != expected_md5:
        raise ValueError("Data archive does not match Zenodo's published checksum.")


def download(config: dict) -> Path:
    """Download the official archive without extracting unknown archive paths."""
    data = config["data"]
    path = ROOT / data["path"]
    if path.exists():
        verify_archive(path, data["md5"])
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / "wind.zip"
        with urlopen(data["url"], timeout=30) as response, pending.open("wb") as output:
            shutil.copyfileobj(response, output)
        verify_archive(pending, data["md5"])
        pending.replace(path)
    return path


def read_tsf(path: Path, config: dict) -> tuple[datetime, np.ndarray]:
    """Read the official single four-second series; gaps are never dropped or filled."""
    data = config["data"]
    if data["cadence_seconds"] != CADENCE:
        raise ValueError("Wind pipeline requires a four-second series.")
    verify_archive(path, data["md5"])
    with ZipFile(path) as archive, archive.open(data["member"]) as source:
        headers = {}
        for line in source:
            line = line.strip()
            if line == b"@data":
                break
            if line.startswith(b"@") and b" " in line:
                key, value = line.split(b" ", 1)
                headers[key] = value
        if headers.get(b"@frequency") != b"4_seconds" or headers.get(b"@missing") != b"false":
            raise ValueError("Unexpected archive cadence or missing-value declaration.")
        _, stamp, encoded = source.readline().strip().split(b":", 2)
        if any(row.strip() for row in source):
            raise ValueError("Expected exactly one wind series.")
    if b"?" in encoded or encoded.count(b",") + 1 != data["expected_rows"]:
        raise ValueError("Unexpected sample count or missing reading.")
    start = datetime.strptime(stamp.decode("ascii"), "%Y-%m-%d %H-%M-%S").replace(tzinfo=UTC)
    values = np.fromstring(encoded.decode("ascii"), sep=",", dtype=np.float64)
    if len(values) != data["expected_rows"]:
        raise ValueError("Could not parse complete observation sequence.")
    validate_values(values)
    return start, values


def main() -> None:
    """Download and/or inspect the official archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    config = load_config()
    path = download(config) if args.download else ROOT / config["data"]["path"]
    start, values = read_tsf(path, config)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    LOGGER.info(
        "%s four-second MW observations; start=%s; range=%g to %g MW",
        f"{len(values):,}",
        start.isoformat(),
        values.min(),
        values.max(),
    )


if __name__ == "__main__":
    main()
