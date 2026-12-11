"""
Fill the data PVC (/usr/data) from a packaged tarball before the server starts.

Runs once per container start (see the production CMD in backend/Dockerfile). Configured by
two env vars, set in helm/values.yaml:

    DATA_BUNDLE_URL     direct-download URL of the tarball (for a cloud.inf.ethz.ch public
                        share: the share link with "/download" appended)
    DATA_BUNDLE_SHA256  sha256 of that tarball; doubles as its version

If DATA_ROOT already holds the bundle with that sha256 (marker file), nothing happens. Otherwise
the tarball is downloaded onto the PVC, checked against the sha256, and unpacked over DATA_ROOT.
Existing files with the same path are overwritten; everything else (uploaded graphs/models) is
left alone. The marker is written last, so an interrupted run is retried on the next start.

Never blocks the server: on any failure it logs and exits 0, and the backend starts with
whatever data is already there.

To publish new data: pack it (`COPYFILE_DISABLE=1 tar -cf pv_upload.tar .` inside the folder
that mirrors /usr/data), upload it, update both values in helm/values.yaml, redeploy.
"""

import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/usr/data"))
URL = os.environ.get("DATA_BUNDLE_URL", "").strip()
SHA256 = os.environ.get("DATA_BUNDLE_SHA256", "").strip().lower()

MARKER = DATA_ROOT / ".data_bundle_sha256"
TMP_TAR = DATA_ROOT / ".data_bundle.tar.part"
CHUNK = 8 * 1024 * 1024


def log(msg: str) -> None:
    print(f"[fetch_data] {msg}", flush=True)


def main() -> None:
    if not URL or not SHA256:
        log("DATA_BUNDLE_URL / DATA_BUNDLE_SHA256 not set, skipping")
        return
    if MARKER.exists() and MARKER.read_text().strip() == SHA256:
        log(f"data bundle {SHA256[:12]} already in place, skipping")
        return

    log(f"downloading data bundle {SHA256[:12]} into {DATA_ROOT}")
    h = hashlib.sha256()
    done = next_report = 0
    with urllib.request.urlopen(URL, timeout=60) as resp, open(TMP_TAR, "wb") as out:
        while chunk := resp.read(CHUNK):
            out.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if done >= next_report:
                log(f"  {done / 1e9:.2f} GB")
                next_report += 250_000_000
    if h.hexdigest() != SHA256:
        raise RuntimeError(f"sha256 mismatch: got {h.hexdigest()}, expected {SHA256}")

    log("checksum ok, unpacking")
    with tarfile.open(TMP_TAR) as tar:
        tar.extractall(DATA_ROOT, filter="data")
    TMP_TAR.unlink()
    MARKER.write_text(SHA256 + "\n")
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never keep the server from starting
        log(f"FAILED, starting with existing data: {e}")
        TMP_TAR.unlink(missing_ok=True)
    sys.exit(0)
