#!/usr/bin/env python3
"""Fetch every Nth test frame of data/test_64E_KITTI_*.txt from the public KITTI raw bucket.

Only the wanted velodyne .bin members are read from the remote zip files (HTTP ranges).
Usage: fetch_data.py <R-PCC folder> <output folder> [N, default 40]
Writes <out>/<scene>/<drive>/<frame>.bin and <out>/<scene>.txt. KITTI is CC BY-NC-SA 3.0.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BUCKET = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"


class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file."""

    def __init__(self, url):
        super().__init__()
        self.url, self.pos, self.fetched = url, 0, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        end = min(self.pos + len(buf), self.size)
        if end <= self.pos:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        buf[: len(data)] = data
        self.pos += len(data)
        self.fetched += len(data)
        return len(data)


def main():
    repo, out = Path(sys.argv[1]), Path(sys.argv[2])
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    total = 0
    for scene in ("city", "residential", "campus", "road"):
        lines = (repo / f"data/test_64E_KITTI_{scene}.txt").read_text().split()[::step]
        drives = {}
        for line in lines:
            parts = line.split("/")
            drives.setdefault(parts[-4], []).append("/".join(parts[-5:]))
        for drive, members in drives.items():
            todo = [m for m in members if not (out / scene / drive / m.split("/")[-1]).exists()]
            if not todo:
                continue
            remote = HttpFile(f"{BUCKET}/{drive[:-5]}/{drive}.zip")
            with zipfile.ZipFile(io.BufferedReader(remote, 1 << 20)) as z:
                for m in todo:
                    target = out / scene / drive / m.split("/")[-1]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(m))  # the CRC is checked by zipfile
            total += remote.fetched
            print(scene, drive, len(todo), "frames", flush=True)
        rel = [f"{scene}/{ln.split('/')[-4]}/{ln.split('/')[-1]}" for ln in lines]
        (out / f"{scene}.txt").write_text("\n".join(rel) + "\n")
    print(f"done, {total / 1e6:.0f} MB transferred")


if __name__ == "__main__":
    main()
