"""Read single EngineMT-QA windows from the Hugging Face Hub without downloading the 18.8 GB file.

``seq_data`` is stored as one contiguous, uncompressed array, so a window is a byte range. The
reader finds the array's offset from the HDF5 header, resolves the file's storage address once
(the Hub limits anonymous resolves) and then fetches the windows it is asked for with HTTP range
requests. It has the same ``read(ids)`` as the local ``WindowReader`` and keeps nothing on disk.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from efficient_tslm.data.enginemt import (
    CYCLES_PER_HISTORY,
    NUM_CHANNELS,
    REPO_ID,
    REVISION,
    WINDOW_STEPS,
)

FILE = "time_series_data.h5"
_AGENT = {"User-Agent": "efficient-tslm"}


class RemoteWindowReader:
    def __init__(self, repo_id: str = REPO_ID, revision: str = REVISION, threads: int = 32):
        import h5py
        from huggingface_hub import HfFileSystem, hf_hub_url

        with HfFileSystem().open(f"datasets/{repo_id}@{revision}/{FILE}", "rb", block_size=2**20) as f:
            data = h5py.File(f, "r")["seq_data"]
            if data.chunks is not None or data.compression is not None:
                raise ValueError("seq_data is chunked or compressed; range reads need a contiguous array")
            self.offset, self.shape, self.dtype = data.id.get_offset(), data.shape, data.dtype.newbyteorder("<")
        self.hub_url = hf_hub_url(repo_id, FILE, repo_type="dataset", revision=revision)
        self.threads = threads
        self._row_bytes = int(np.prod(self.shape[1:])) * self.dtype.itemsize
        self._lock, self._local, self._storage_url = threading.Lock(), threading.local(), None

    def _resolve(self, force: bool = False) -> str:
        import requests

        with self._lock:
            if self._storage_url is None or force:
                url = self.hub_url
                while True:
                    r = requests.get(url, headers={"Range": "bytes=0-7", **_AGENT}, timeout=60, allow_redirects=False)
                    if r.status_code == 429:
                        time.sleep(int(r.headers.get("Retry-After", "60")) + 2)
                    elif r.status_code in (301, 302, 303, 307, 308):
                        url = r.headers["Location"]
                        url = url if url.startswith("http") else "https://huggingface.co" + url
                    else:
                        break
                self._storage_url = url
            return self._storage_url

    def window(self, window_id: int, steps: int = WINDOW_STEPS) -> np.ndarray:
        """Window ``window_id`` (1-based, as in the question files), its first ``steps`` steps."""
        import requests

        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers.update(_AGENT)
        start = self.offset + (window_id - 1) * self._row_bytes
        size = steps * NUM_CHANNELS * self.dtype.itemsize
        for _ in range(6):
            try:
                r = self._local.session.get(
                    self._resolve(), headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=60
                )
            except requests.RequestException:
                time.sleep(1)
                continue
            if r.status_code == 206 and len(r.content) == size:
                return np.frombuffer(r.content, dtype=self.dtype).reshape(steps, NUM_CHANNELS).astype(np.float32)
            if r.status_code in (401, 403):
                self._resolve(force=True)
            elif r.status_code == 429:
                time.sleep(int(r.headers.get("Retry-After", "30")) + 1)
        raise RuntimeError(f"window {window_id}: range read failed")

    def read(self, ids: tuple[int, ...], steps_per_cycle: int = WINDOW_STEPS // CYCLES_PER_HISTORY) -> np.ndarray:
        """Same contract as ``WindowReader.read``: one window, or the first ``steps_per_cycle`` steps of each of ten."""
        if len(ids) == 1:
            return self.window(ids[0])
        return np.concatenate([self.window(i, steps_per_cycle) for i in ids])

    def read_many(self, id_tuples: list[tuple[int, ...]]) -> list[np.ndarray]:
        self._resolve()
        with ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(self.read, id_tuples))
