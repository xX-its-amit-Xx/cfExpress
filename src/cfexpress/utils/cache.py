# SPDX-License-Identifier: GPL-3.0-or-later
"""
Disk-backed coverage-array cache for cfExpress.

Motivation
----------
Computing coverage arrays across thousands of TSS windows in a large BAM file
is I/O-bound and benefits enormously from caching.  A typical 30× WGS BAM
processed over ~20 000 TSS sites takes ~15–30 minutes; caching reduces
subsequent runs to seconds.

Cache design
------------
Each cache entry is stored as a ``.npy`` file under ``cache_dir``.  The
file name encodes a SHA-256 digest of the cache key components:

    key = (bam_path_hash, chrom, start, end, mapq_min)

The ``bam_path_hash`` itself is computed from both the *absolute path* and the
*modification time* (mtime) of the BAM file.  This means cache entries are
automatically invalidated when the BAM is replaced or reprocessed, without
requiring the user to manually clear the cache.

Thread / process safety
-----------------------
Writes are performed atomically using a ``tempfile`` → ``rename`` pattern so
that a crashed worker never leaves a partially-written cache file.  Multiple
workers fetching the same key simultaneously may redundantly compute it, but
they will not corrupt each other's output.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class CoverageCache:
    """
    Disk-backed cache for numpy coverage arrays.

    Each cache entry is identified by a tuple::

        (bam_path, chrom, start, end, mapq_min)

    The BAM path component incorporates the file's mtime so that stale entries
    (from a different run or a re-aligned BAM) are never silently reused.

    Parameters
    ----------
    cache_dir :
        Directory under which ``.npy`` cache files are stored.  Created
        automatically if it does not already exist.

    Examples
    --------
    >>> cache = CoverageCache(Path("/tmp/cfexpress_cache"))
    >>> key = cache.make_key("/data/sample.bam", "chr1", 1000000, 1002000, 20)
    >>> arr = cache.get(key)
    >>> if arr is None:
    ...     arr = compute_coverage(...)
    ...     cache.put(key, arr)
    """

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Key construction
    # ------------------------------------------------------------------

    def make_key(
        self,
        bam_path: str | Path,
        chrom: str,
        start: int,
        end: int,
        mapq_min: int,
    ) -> tuple[str, str, int, int, int]:
        """
        Build a cache key that embeds the BAM file identity (path + mtime).

        Parameters
        ----------
        bam_path :
            Path to the BAM or CRAM file.
        chrom :
            Chromosome / contig name.
        start :
            Region start (0-based, inclusive).
        end :
            Region end (0-based, exclusive).
        mapq_min :
            Minimum mapping quality used during coverage computation.

        Returns
        -------
        tuple[str, str, int, int, int]
            ``(bam_hash, chrom, start, end, mapq_min)`` where ``bam_hash`` is
            a hex-encoded SHA-256 digest of the absolute BAM path and its mtime.

        Notes
        -----
        If the BAM file does not exist (e.g. during testing), mtime falls back
        to ``0`` so that the key is still constructable.
        """
        bam_path = Path(bam_path).resolve()
        try:
            mtime = str(bam_path.stat().st_mtime)
        except FileNotFoundError:
            logger.warning(
                "BAM file not found when making cache key: %s — using mtime=0", bam_path
            )
            mtime = "0"

        digest = hashlib.sha256(
            f"{bam_path}::{mtime}".encode()
        ).hexdigest()[:16]  # 16 hex chars = 64 bits, sufficient for uniqueness

        return (digest, chrom, start, end, mapq_min)

    # ------------------------------------------------------------------
    # Cache key → file path
    # ------------------------------------------------------------------

    def _key_to_path(self, key: tuple) -> Path:
        """
        Convert a cache key tuple to an on-disk ``.npy`` file path.

        The file name is derived by SHA-256-hashing the full string
        representation of the key so that no path component contains characters
        that are invalid on any OS.

        Parameters
        ----------
        key :
            Any hashable tuple (as returned by :meth:`make_key`).

        Returns
        -------
        Path
            Absolute path to the ``.npy`` file (which may or may not exist).
        """
        key_str = "__".join(str(k) for k in key)
        file_digest = hashlib.sha256(key_str.encode()).hexdigest()
        # Two-level directory structure (first 2 chars) avoids huge flat dirs
        return self.cache_dir / file_digest[:2] / (file_digest + ".npy")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, key: tuple) -> Optional[np.ndarray]:
        """
        Retrieve a cached coverage array, or ``None`` on cache miss.

        Parameters
        ----------
        key :
            Cache key as returned by :meth:`make_key`.

        Returns
        -------
        np.ndarray or None
            The cached array, or ``None`` if the entry does not exist or
            cannot be read (e.g. corrupted file).
        """
        path = self._key_to_path(key)
        if not path.exists():
            return None
        try:
            arr: np.ndarray = np.load(str(path), allow_pickle=False)
            logger.debug("Cache hit: %s", path.name)
            return arr
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load cache entry %s: %s — ignoring", path, exc)
            # Remove the corrupted entry so it gets recomputed cleanly
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    def put(self, key: tuple, arr: np.ndarray) -> None:
        """
        Store a coverage array under *key*.

        The write is performed atomically: the array is first saved to a
        temporary file in the same directory, then renamed into place.  This
        prevents readers from observing a partially-written file.

        Parameters
        ----------
        key :
            Cache key as returned by :meth:`make_key`.
        arr :
            Numpy array to store.  Must be serialisable with
            ``numpy.save(..., allow_pickle=False)``.

        Raises
        ------
        OSError
            If the write fails for reasons other than a concurrent rename race
            (which is silently ignored on POSIX).
        """
        path = self._key_to_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Write to a sibling temp file, then rename atomically
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=".tmp_", suffix=".npy"
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                np.save(fh, arr, allow_pickle=False)
            # On POSIX rename is atomic; on Windows it may raise if target exists
            try:
                os.replace(tmp_path, path)
            except OSError:
                # Another worker already wrote the same key — that's fine
                os.unlink(tmp_path)
        except Exception:
            # Clean up the temp file if anything goes wrong
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        logger.debug("Cache put: %s", path.name)

    def clear(self) -> int:
        """
        Delete all entries in this cache directory.

        Returns
        -------
        int
            Number of ``.npy`` files removed.
        """
        removed = 0
        for npy_file in self.cache_dir.rglob("*.npy"):
            try:
                npy_file.unlink()
                removed += 1
            except OSError as exc:
                logger.warning("Could not remove cache file %s: %s", npy_file, exc)
        logger.info("Cleared %d cache entries from %s", removed, self.cache_dir)
        return removed

    def size(self) -> tuple[int, int]:
        """
        Count the number of cached entries and their total disk usage.

        Returns
        -------
        tuple[int, int]
            ``(n_entries, total_bytes)``
        """
        n = 0
        total_bytes = 0
        for npy_file in self.cache_dir.rglob("*.npy"):
            try:
                total_bytes += npy_file.stat().st_size
                n += 1
            except OSError:
                pass
        return n, total_bytes

    def __repr__(self) -> str:
        n, total_bytes = self.size()
        return (
            f"CoverageCache(cache_dir={self.cache_dir!r}, "
            f"entries={n}, size={total_bytes / 1024 / 1024:.1f} MiB)"
        )


__all__: list[str] = ["CoverageCache"]
