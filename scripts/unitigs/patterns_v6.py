#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import os
import pickle
import re
import shutil
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

__version__ = "0.6.0"

CHECKPOINT_VERSION = 2
EXIT_INCOMPLETE = 64  # tells SLURM/PBS wrapper to resubmit


# ─────────────────────────────────────────────────────────────
# Utils
# ─────────────────────────────────────────────────────────────

def clean_sample_name(name: str) -> str:
    name = re.sub(r"\.unitigs(\.filtered)?$", "", name)
    name = re.sub(r"\.fa(sta)?(\.gz)?$", "", name)
    return name


def _gzip_companion(src: Path, dst: Path):
    with open(src, "rb") as f_in, gzip.open(dst, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def _write_01_matrix_fast(
    path: Path,
    *,
    row_labels,
    matrix: np.ndarray,
    col_labels,
    row_header: str,
    write_chunk_rows: int = 10_000,
    time_check=None,
    progress_label: str = "",
    start_row: int = 0,
    append: bool = False,
) -> tuple[bool, int]:
    """Write a 0/1 uint8 matrix as TSV using numpy byte buffers.

    ~100x faster than the Python `"\\t".join(map(str, row))` approach for wide
    matrices because it avoids per-value str() calls.

    Returns:
      (completed, next_row_idx)
      - completed=True  -> fully written, next_row_idx == n_rows
      - completed=False -> interrupted, resume from next_row_idx
    """
    n_rows, n_cols = matrix.shape
    data_row_len = 2 * n_cols + 1  # '\t'+val for each col, + trailing '\n'

    if start_row < 0:
        start_row = 0
    if start_row > n_rows:
        start_row = n_rows

    if append and start_row > 0 and not path.exists():
        # File disappeared between runs; safest fallback is full rewrite.
        append = False
        start_row = 0

    mode = "ab" if append and start_row > 0 else "wb"
    with open(path, mode, buffering=8 * 1024 * 1024) as f:
        if mode == "wb":
            header = (
                row_header.encode()
                + b"\t"
                + "\t".join(col_labels).encode()
                + b"\n"
            )
            f.write(header)

        for chunk_start in range(start_row, n_rows, write_chunk_rows):
            chunk_end = min(chunk_start + write_chunk_rows, n_rows)
            n_chunk = chunk_end - chunk_start
            chunk_mat = matrix[chunk_start:chunk_end]

            # Build the numeric portion of each row in one numpy alloc:
            #   \t v \t v ... \t v \n   (length 2*n_cols + 1)
            data_block = np.empty((n_chunk, data_row_len), dtype=np.uint8)
            data_block[:, 0:2 * n_cols:2] = ord("\t")
            data_block[:, 1:2 * n_cols:2] = chunk_mat + 48  # uint8 '0' or '1'
            data_block[:, -1] = ord("\n")

            # Concatenate label + numeric bytes for each row in the chunk
            buf = bytearray()
            for i in range(n_chunk):
                buf.extend(row_labels[chunk_start + i].encode())
                buf.extend(data_block[i].tobytes())
            f.write(buf)

            if progress_label and (chunk_end % (write_chunk_rows * 5) == 0
                                   or chunk_end == n_rows):
                print(f"[INFO]   {progress_label}: {chunk_end}/{n_rows} rows",
                      flush=True)

            if time_check is not None and time_check():
                return False, chunk_end

    return True, n_rows


def _write_rtab_stream(
    path: Path,
    *,
    sorted_pids,
    all_packed: np.ndarray,
    n_samples: int,
    sample_names,
    write_chunk_rows: int = 10_000,
    time_check=None,
    progress_label: str = "writing patterns.rtab",
    start_row: int = 0,
    append: bool = False,
) -> tuple[bool, int]:
    """Write rtab (patterns x samples) by unpacking small chunks of `all_packed`.

    Replaces the old path that materialised the full (n_patterns, n_samples)
    uint8 matrix in RAM.  Per-chunk RAM is ~chunk_rows * n_samples bytes.
    """
    n_rows = all_packed.shape[0]
    if len(sorted_pids) != n_rows:
        raise ValueError(
            f"sorted_pids length {len(sorted_pids)} != all_packed rows {n_rows}"
        )

    data_row_len = 2 * n_samples + 1

    if start_row < 0:
        start_row = 0
    if start_row > n_rows:
        start_row = n_rows

    if append and start_row > 0 and not path.exists():
        append = False
        start_row = 0

    mode = "ab" if append and start_row > 0 else "wb"
    with open(path, mode, buffering=8 * 1024 * 1024) as f:
        if mode == "wb":
            header = (
                b"pattern_id\t"
                + "\t".join(sample_names).encode()
                + b"\n"
            )
            f.write(header)

        for chunk_start in range(start_row, n_rows, write_chunk_rows):
            chunk_end = min(chunk_start + write_chunk_rows, n_rows)
            n_chunk = chunk_end - chunk_start

            # mmap slice -> in-RAM copy of just this chunk before unpacking
            chunk_packed = np.ascontiguousarray(all_packed[chunk_start:chunk_end])
            chunk_mat = np.unpackbits(chunk_packed, axis=1)[:, :n_samples]
            del chunk_packed

            data_block = np.empty((n_chunk, data_row_len), dtype=np.uint8)
            data_block[:, 0:2 * n_samples:2] = ord("\t")
            data_block[:, 1:2 * n_samples:2] = chunk_mat + 48
            data_block[:, -1] = ord("\n")
            del chunk_mat

            buf = bytearray()
            for i in range(n_chunk):
                buf.extend(sorted_pids[chunk_start + i].encode())
                buf.extend(data_block[i].tobytes())
            f.write(buf)
            del buf, data_block

            if progress_label and (chunk_end % (write_chunk_rows * 5) == 0
                                   or chunk_end == n_rows):
                print(f"[INFO]   {progress_label}: {chunk_end}/{n_rows} rows",
                      flush=True)

            if time_check is not None and time_check():
                return False, chunk_end

    return True, n_rows


def _write_ml_stream(
    path: Path,
    *,
    sample_names,
    sorted_pids,
    all_packed: np.ndarray,
    n_samples: int,
    write_chunk_rows: int = 100,
    time_check=None,
    progress_label: str = "writing patterns.samples.tsv",
    start_row: int = 0,
    append: bool = False,
) -> tuple[bool, int]:
    """Write the ML matrix (samples x patterns) without ever materialising the
    full unpacked matrix.

    For each chunk of `write_chunk_rows` samples we slice the corresponding
    byte-columns out of `all_packed`, unpack only those bytes, and transpose
    a small (n_chunk, n_patterns) block.  Memory per chunk is roughly
        chunk_rows * n_patterns  bytes  (for the chunk_mat)
      + chunk_rows * (2*n_patterns + 1) bytes  (for the text data_block)
    """
    n_patterns = all_packed.shape[0]
    if len(sorted_pids) != n_patterns:
        raise ValueError(
            f"sorted_pids length {len(sorted_pids)} != all_packed rows {n_patterns}"
        )
    n_rows = len(sample_names)
    if n_rows != n_samples:
        raise ValueError(
            f"sample_names length {n_rows} != n_samples {n_samples}"
        )

    data_row_len = 2 * n_patterns + 1

    if start_row < 0:
        start_row = 0
    if start_row > n_rows:
        start_row = n_rows

    if append and start_row > 0 and not path.exists():
        append = False
        start_row = 0

    mode = "ab" if append and start_row > 0 else "wb"
    with open(path, mode, buffering=8 * 1024 * 1024) as f:
        if mode == "wb":
            header = b"isolate\t" + "\t".join(sorted_pids).encode() + b"\n"
            f.write(header)

        chunk_start = start_row
        while chunk_start < n_rows:
            chunk_end = min(chunk_start + write_chunk_rows, n_rows)
            n_chunk = chunk_end - chunk_start

            byte_start = chunk_start // 8
            byte_end = (chunk_end - 1) // 8 + 1
            byte_chunk = np.ascontiguousarray(all_packed[:, byte_start:byte_end])
            unpacked = np.unpackbits(byte_chunk, axis=1)
            del byte_chunk

            col_offset = chunk_start - byte_start * 8
            samples_block = unpacked[:, col_offset:col_offset + n_chunk]
            chunk_mat = np.ascontiguousarray(samples_block.T)
            del unpacked, samples_block

            data_block = np.empty((n_chunk, data_row_len), dtype=np.uint8)
            data_block[:, 0:2 * n_patterns:2] = ord("\t")
            data_block[:, 1:2 * n_patterns:2] = chunk_mat + 48
            data_block[:, -1] = ord("\n")
            del chunk_mat

            buf = bytearray()
            for i in range(n_chunk):
                buf.extend(sample_names[chunk_start + i].encode())
                buf.extend(data_block[i].tobytes())
            f.write(buf)
            del buf, data_block

            if progress_label and (chunk_end % (write_chunk_rows * 5) == 0
                                   or chunk_end == n_rows):
                print(f"[INFO]   {progress_label}: {chunk_end}/{n_rows} rows",
                      flush=True)

            chunk_start = chunk_end

            if time_check is not None and time_check():
                return False, chunk_end

    return True, n_rows


def _save_checkpoint(ckpt_path: Path, state: dict) -> None:
    """Atomically save state: write to .tmp then rename (survives mid-write crash)."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, ckpt_path)


def _load_checkpoint(ckpt_path: Path) -> dict:
    with open(ckpt_path, "rb") as f:
        return pickle.load(f)


def _count_data_rows(path: Path) -> int:
    """Count data rows (excluding header)."""
    n_newlines = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            n_newlines += chunk.count(b"\n")
    # At least header exists if file is valid.
    return max(0, n_newlines - 1)


def print_status(
    *,
    input_path: Path,
    outdir: Path,
    prefix: str,
    count_rows: bool = False,
) -> int:
    checkpoint_path = outdir / f"{prefix}.checkpoint.pkl"
    done_marker = outdir / f"{prefix}.DONE"
    summary_path = outdir / f"{prefix}.summary.txt"
    patterns_rtab = outdir / f"{prefix}.rtab"
    ml_matrix = outdir / f"{prefix}.samples.tsv"
    pattern_map = outdir / f"{prefix}.pattern_map.tsv"
    pattern_stats = outdir / f"{prefix}.pattern_stats.tsv"

    print(f"[STATUS] Input: {input_path}")
    print(f"[STATUS] Output dir: {outdir}")
    print(f"[STATUS] Prefix: {prefix}")

    if done_marker.exists():
        print("[STATUS] State: COMPLETE")
        print(f"[STATUS] DONE marker: {done_marker}")
        print(f"[STATUS] Summary exists: {summary_path.exists()}")
        print(f"[STATUS] rtab exists: {patterns_rtab.exists()}")
        print(f"[STATUS] samples exists: {ml_matrix.exists()}")
        print(f"[STATUS] map exists: {pattern_map.exists()}")
        print(f"[STATUS] stats exists: {pattern_stats.exists()}")
        return 0

    if not checkpoint_path.exists():
        print("[STATUS] State: NOT STARTED (no checkpoint, no DONE marker)")
        return 0

    try:
        st = _load_checkpoint(checkpoint_path)
    except Exception as e:
        print(f"[STATUS] State: CHECKPOINT CORRUPT/UNREADABLE ({e})")
        return 1

    rows_done = int(st.get("total_unitigs", 0))
    patterns = len(st.get("sig_to_pid", {}))
    kept = int(st.get("kept_after_filters", 0))
    drop_lp = int(st.get("dropped_low_present", 0))
    drop_la = int(st.get("dropped_low_absent", 0))
    nonbinary = int(st.get("nonbinary_rows", 0))
    done_reading = bool(st.get("done_reading", False))
    write_state = st.get("write_state", {})
    ckpt_mtime = time.ctime(checkpoint_path.stat().st_mtime)

    print("[STATUS] State: IN PROGRESS")
    print(f"[STATUS] Checkpoint: {checkpoint_path}")
    print(f"[STATUS] Checkpoint time: {ckpt_mtime}")
    print(f"[STATUS] Rows processed: {rows_done}")
    print(f"[STATUS] Patterns so far: {patterns}")
    print(f"[STATUS] Kept rows: {kept}")
    print(f"[STATUS] Dropped low-present: {drop_lp}")
    print(f"[STATUS] Dropped low-absent: {drop_la}")
    print(f"[STATUS] Non-binary rows: {nonbinary}")
    print(f"[STATUS] Done reading input: {done_reading}")
    if write_state:
        print(f"[STATUS] Write stage: {write_state.get('stage', 'unknown')}")
        print(f"[STATUS]   rtab_row_idx: {write_state.get('rtab_row_idx', 0)}")
        print(f"[STATUS]   ml_row_idx: {write_state.get('ml_row_idx', 0)}")

    if count_rows:
        total_rows = _count_data_rows(input_path)
        if total_rows > 0:
            pct = 100.0 * rows_done / total_rows
            print(f"[STATUS] Total rows in input: {total_rows}")
            print(f"[STATUS] Approx progress: {pct:.2f}%")
        else:
            print("[STATUS] Total rows in input: 0")
            print("[STATUS] Approx progress: n/a")
    else:
        print("[STATUS] Approx progress: unknown "
              "(use --status-count-rows to compute total-row percentage)")

    return 0


def _csv_batch_iter(path, *, separator, batch_size, skip_rows_after_header=0):
    """Yield DataFrame batches. Supports resume via skip_rows_after_header.

    Works across Polars versions: tries modern scan_csv + collect_batches first,
    falls back to read_csv_batched with manual row-skipping.
    """
    # Try modern scan_csv + collect_batches (ideal path)
    try:
        scan_kwargs = dict(separator=separator, infer_schema_length=0, has_header=True)
        if skip_rows_after_header > 0:
            scan_kwargs["skip_rows_after_header"] = skip_rows_after_header
        scan = pl.scan_csv(path, **scan_kwargs)

        if hasattr(scan, "collect_batches"):
            try:
                yield from scan.collect_batches(batch_size=batch_size)
                return
            except TypeError:
                try:
                    yield from scan.collect_batches(batch_size)
                    return
                except TypeError:
                    pass
    except TypeError:
        pass

    # Fallback: read_csv_batched + manual row skipping
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        reader = pl.read_csv_batched(
            path, separator=separator, batch_size=batch_size,
            infer_schema_length=0, has_header=True,
        )

    rows_to_skip = skip_rows_after_header
    while True:
        b = reader.next_batches(1)
        if b is None or b[0].height == 0:
            return
        df = b[0]
        if rows_to_skip > 0:
            if df.height <= rows_to_skip:
                rows_to_skip -= df.height
                continue
            df = df.slice(rows_to_skip, df.height - rows_to_skip)
            rows_to_skip = 0
        yield df


def _write_pattern_map_resume(
    path: Path,
    *,
    sorted_pids: list[str],
    pid_to_unitigs: dict[str, list[str]],
    state: dict,
    time_check,
) -> bool:
    pid_idx = int(state.get("pattern_map_pid_idx", 0))
    uid_idx = int(state.get("pattern_map_uid_idx", 0))
    append = pid_idx > 0 or uid_idx > 0
    if append and not path.exists():
        pid_idx = 0
        uid_idx = 0
        append = False
        state["pattern_map_pid_idx"] = 0
        state["pattern_map_uid_idx"] = 0

    mode = "a" if append else "w"
    with open(path, mode) as f:
        if mode == "w":
            f.write("pattern_id\tunitig_id\n")

        n_written = 0
        for p_i in range(pid_idx, len(sorted_pids)):
            pid = sorted_pids[p_i]
            uids = pid_to_unitigs[pid]
            u_start = uid_idx if p_i == pid_idx else 0
            for u_i in range(u_start, len(uids)):
                f.write(f"{pid}\t{uids[u_i]}\n")
                n_written += 1
                if n_written % 100_000 == 0 and time_check():
                    state["pattern_map_pid_idx"] = p_i
                    state["pattern_map_uid_idx"] = u_i + 1
                    return False
            uid_idx = 0

    state["pattern_map_pid_idx"] = len(sorted_pids)
    state["pattern_map_uid_idx"] = 0
    return True


def _write_pattern_stats_resume(
    path: Path,
    *,
    sorted_pids: list[str],
    pid_to_prev: dict[str, int],
    pid_to_unitigs: dict[str, list[str]],
    state: dict,
    time_check,
) -> bool:
    idx = int(state.get("pattern_stats_idx", 0))
    append = idx > 0
    if append and not path.exists():
        idx = 0
        append = False
        state["pattern_stats_idx"] = 0

    mode = "a" if append else "w"
    with open(path, mode) as f:
        if mode == "w":
            f.write("pattern_id\tprevalence\tn_unitigs_in_pattern\n")
        for i in range(idx, len(sorted_pids)):
            pid = sorted_pids[i]
            f.write(f"{pid}\t{pid_to_prev[pid]}\t{len(pid_to_unitigs[pid])}\n")
            if (i + 1) % 100_000 == 0 and time_check():
                state["pattern_stats_idx"] = i + 1
                return False

    state["pattern_stats_idx"] = len(sorted_pids)
    return True


def _write_sparse_long_resume(
    path: Path,
    *,
    sorted_pids: list[str],
    all_packed: np.ndarray,
    n_samples: int,
    sample_names: list[str],
    state: dict,
    time_check,
) -> bool:
    pid_idx = int(state.get("sparse_pid_idx", 0))
    sample_floor = int(state.get("sparse_sample_floor", 0))
    append = pid_idx > 0 or sample_floor > 0
    if append and not path.exists():
        pid_idx = 0
        sample_floor = 0
        append = False
        state["sparse_pid_idx"] = 0
        state["sparse_sample_floor"] = 0

    mode = "a" if append else "w"
    with open(path, mode) as f:
        if mode == "w":
            f.write("isolate\tpattern_id\tvalue\n")

        n_written = 0
        for p_i in range(pid_idx, len(sorted_pids)):
            pid = sorted_pids[p_i]
            row_packed = np.ascontiguousarray(all_packed[p_i:p_i + 1])
            row_unpacked = np.unpackbits(row_packed, axis=1)[0, :n_samples]
            ones = np.where(row_unpacked == 1)[0]
            start_k = 0
            if p_i == pid_idx and sample_floor > 0:
                start_k = int(np.searchsorted(ones, sample_floor, side="left"))
            for k in range(start_k, len(ones)):
                j = int(ones[k])
                f.write(f"{sample_names[j]}\t{pid}\t1\n")
                n_written += 1
                if n_written % 100_000 == 0 and time_check():
                    state["sparse_pid_idx"] = p_i
                    state["sparse_sample_floor"] = j + 1
                    return False
            sample_floor = 0

    state["sparse_pid_idx"] = len(sorted_pids)
    state["sparse_sample_floor"] = 0
    return True


# ─────────────────────────────────────────────────────────────
# Core
# ─────────────────────────────────────────────────────────────

def run(
    *,
    input_path: Path,
    outdir: Path,
    min_present: int = 1,
    min_absent: int = 0,
    prefix: str = "patterns",
    force_binary: bool = False,
    write_sparse_long: bool = False,
    gzip_outputs: bool = False,
    chunk_size: int = 50_000,
    checkpoint_interval_sec: float = 300.0,
    max_runtime_sec: float | None = None,
    resume: bool = True,
) -> int:
    """Return: 0 = complete, EXIT_INCOMPLETE = partial (resubmit), else = error."""
    outdir.mkdir(parents=True, exist_ok=True)
    start_time = time.monotonic()

    patterns_rtab = outdir / f"{prefix}.rtab"
    patterns_rtab_gz = outdir / f"{prefix}.rtab.gz"
    ml_matrix = outdir / f"{prefix}.samples.tsv"
    ml_matrix_gz = outdir / f"{prefix}.samples.tsv.gz"
    pattern_map_path = outdir / f"{prefix}.pattern_map.tsv"
    pattern_stats_path = outdir / f"{prefix}.pattern_stats.tsv"
    summary_path = outdir / f"{prefix}.summary.txt"
    sparse_long_plain = outdir / f"{prefix}.samples.long.tsv"
    sparse_long_gz = outdir / f"{prefix}.samples.long.tsv.gz"
    checkpoint_path = outdir / f"{prefix}.checkpoint.pkl"
    done_marker = outdir / f"{prefix}.DONE"

    if done_marker.exists():
        print(f"[INFO] DONE marker exists at {done_marker} — job already complete.")
        return 0

    # ── Read header
    with open(input_path, "r") as f:
        header = f.readline().rstrip("\n")
    cols = header.split("\t")
    sample_names = [clean_sample_name(x) for x in cols[1:]]
    n_samples = len(sample_names)

    # ── Fresh state
    sig_to_pid: dict[bytes, str] = {}
    pid_to_bits: dict[str, np.ndarray] = {}
    pid_to_prev: dict[str, int] = {}
    pid_to_unitigs: defaultdict[str, list] = defaultdict(list)
    total_unitigs = 0
    nonbinary_rows = 0
    dropped_low_present = 0
    dropped_low_absent = 0
    kept_after_filters = 0
    done_reading = False
    write_state = {
        "stage": "pattern_map",
        "pattern_map_pid_idx": 0,
        "pattern_map_uid_idx": 0,
        "pattern_stats_idx": 0,
        "rtab_row_idx": 0,
        "ml_row_idx": 0,
        "sparse_pid_idx": 0,
        "sparse_sample_floor": 0,
    }

    # Args that must match for resume to be safe
    args_sig = dict(
        input_path=str(input_path.resolve()),
        min_present=min_present,
        min_absent=min_absent,
        force_binary=force_binary,
        n_samples=n_samples,
    )

    # ── Load checkpoint if present
    if resume and checkpoint_path.exists():
        try:
            st = _load_checkpoint(checkpoint_path)
        except Exception as e:
            print(f"[WARN] Could not load checkpoint ({e}); starting fresh.")
        else:
            if st.get("version") != CHECKPOINT_VERSION:
                print("[WARN] Checkpoint version mismatch; starting fresh.")
            elif st.get("args_sig") != args_sig:
                print("[WARN] Checkpoint args differ from current run; starting fresh.")
            else:
                sig_to_pid = st["sig_to_pid"]
                pid_to_bits = st["pid_to_bits"]
                pid_to_prev = st["pid_to_prev"]
                pid_to_unitigs = defaultdict(list, st["pid_to_unitigs"])
                total_unitigs = st["total_unitigs"]
                nonbinary_rows = st["nonbinary_rows"]
                dropped_low_present = st["dropped_low_present"]
                dropped_low_absent = st["dropped_low_absent"]
                kept_after_filters = st["kept_after_filters"]
                done_reading = st.get("done_reading", False)
                write_state = st.get("write_state", write_state)
                print(
                    f"[INFO] Resumed from checkpoint: {total_unitigs} rows processed, "
                    f"{len(sig_to_pid)} patterns so far, done_reading={done_reading}, "
                    f"stage={write_state.get('stage', 'pattern_map')}"
                )

    print(f"[INFO] Samples: {n_samples}")

    def _dump_state():
        state = dict(
            version=CHECKPOINT_VERSION,
            args_sig=args_sig,
            sig_to_pid=sig_to_pid,
            pid_to_bits=pid_to_bits,
            pid_to_prev=pid_to_prev,
            pid_to_unitigs=dict(pid_to_unitigs),
            total_unitigs=total_unitigs,
            nonbinary_rows=nonbinary_rows,
            dropped_low_present=dropped_low_present,
            dropped_low_absent=dropped_low_absent,
            kept_after_filters=kept_after_filters,
            done_reading=done_reading,
            write_state=write_state,
        )
        _save_checkpoint(checkpoint_path, state)

    def _time_exceeded() -> bool:
        if max_runtime_sec is None:
            return False
        return (time.monotonic() - start_time) >= max_runtime_sec

    def _exit_incomplete(reason: str) -> int:
        print(f"[INFO] {reason}", flush=True)
        _dump_state()
        return EXIT_INCOMPLETE

    hasher = hashlib.md5

    # ─────────────────────────────────────────────
    # PHASE 1: read + hash
    # ─────────────────────────────────────────────
    if not done_reading:
        last_ckpt_time = time.monotonic()
        skip = total_unitigs

        if skip > 0:
            print(f"[INFO] Skipping {skip} already-processed rows...")

        for df in _csv_batch_iter(
            input_path, separator="\t",
            batch_size=chunk_size,
            skip_rows_after_header=skip,
        ):
            if df.height == 0:
                continue

            total_unitigs += df.height
            val_cols = df.columns[1:]
            unitig_ids = df[df.columns[0]].to_list()
            arr = df.select(pl.col(val_cols).cast(pl.UInt8)).to_numpy()

            if force_binary:
                arr = (arr > 0).astype(np.uint8)
            else:
                nonbinary_rows += int(np.any(arr > 1, axis=1).sum())

            prevalence = arr.sum(axis=1)
            mask_lp = prevalence < min_present
            mask_la = ~mask_lp & ((n_samples - prevalence) < min_absent)
            dropped_low_present += int(mask_lp.sum())
            dropped_low_absent += int(mask_la.sum())

            keep = ~(mask_lp | mask_la)
            if keep.any():
                arr = (arr[keep] > 0).astype(np.uint8)
                unitig_ids = [unitig_ids[i] for i in np.where(keep)[0]]
                prevalence = prevalence[keep]
                kept_after_filters += len(unitig_ids)

                packed = np.packbits(arr, axis=1)
                hashes = [hasher(row.tobytes()).digest() for row in packed]

                for uid, h, bits, prev in zip(unitig_ids, hashes, packed, prevalence):
                    if h not in sig_to_pid:
                        pid = f"P{len(sig_to_pid)+1:07d}"
                        sig_to_pid[h] = pid
                        pid_to_bits[pid] = bits
                        pid_to_prev[pid] = int(prev)
                    else:
                        pid = sig_to_pid[h]
                    pid_to_unitigs[pid].append(uid)

            print(f"[INFO] Processed {total_unitigs} rows, {len(sig_to_pid)} patterns...",
                  flush=True)

            # Periodic checkpoint
            now = time.monotonic()
            if now - last_ckpt_time >= checkpoint_interval_sec:
                print(f"[CKPT] Saving at row {total_unitigs}...", flush=True)
                _dump_state()
                last_ckpt_time = now

            # Graceful exit for SLURM/PBS
            if _time_exceeded():
                return _exit_incomplete(
                    f"Max runtime ({max_runtime_sec}s) reached during read; "
                    "saving checkpoint and exiting."
                )

        # Finished reading entire file
        done_reading = True
        _dump_state()
        print(f"[INFO] Finished reading all {total_unitigs} rows.", flush=True)

    # ─────────────────────────────────────────────
    # PHASE 2: write outputs (fast, idempotent on retry)
    # ─────────────────────────────────────────────
    if _time_exceeded():
        return _exit_incomplete(
            "Max runtime reached before writing; will retry on next submission."
        )

    # Side-files used to survive resumes after the in-RAM dicts are freed.
    all_packed_path = outdir / f"{prefix}.all_packed.npy"
    sorted_pids_path = outdir / f"{prefix}.sorted_pids.txt"

    if pid_to_bits:
        sorted_pids = sorted(pid_to_bits)
        if not sorted_pids_path.exists():
            with open(sorted_pids_path, "w") as f:
                for pid in sorted_pids:
                    f.write(pid + "\n")
    elif sorted_pids_path.exists():
        with open(sorted_pids_path) as f:
            sorted_pids = [line.rstrip("\n") for line in f if line.strip()]
    else:
        raise RuntimeError(
            "pid_to_bits is empty AND no cached sorted_pids file: "
            "checkpoint state is inconsistent."
        )

    n_patterns = len(sorted_pids)
    print(
        f"[INFO] Writing outputs: {n_patterns} patterns x {n_samples} samples "
        f"(stage={write_state.get('stage', 'pattern_map')})",
        flush=True,
    )

    if write_state["stage"] == "pattern_map":
        ok = _write_pattern_map_resume(
            pattern_map_path,
            sorted_pids=sorted_pids,
            pid_to_unitigs=pid_to_unitigs,
            state=write_state,
            time_check=_time_exceeded,
        )
        if not ok:
            return _exit_incomplete(
                "Max runtime reached while writing pattern_map; "
                "checkpoint saved, will resume in next job."
            )
        write_state["stage"] = "pattern_stats"
        _dump_state()

    if write_state["stage"] == "pattern_stats":
        ok = _write_pattern_stats_resume(
            pattern_stats_path,
            sorted_pids=sorted_pids,
            pid_to_prev=pid_to_prev,
            pid_to_unitigs=pid_to_unitigs,
            state=write_state,
            time_check=_time_exceeded,
        )
        if not ok:
            return _exit_incomplete(
                "Max runtime reached while writing pattern_stats; "
                "checkpoint saved, will resume in next job."
            )
        write_state["stage"] = "rtab"
        _dump_state()

    # ── Compute summary stats now (before we free pid_to_unitigs)
    if "size_counts" not in write_state:
        if pid_to_unitigs:
            sc = Counter(len(v) for v in pid_to_unitigs.values())
            write_state["size_counts"] = {int(k): int(v) for k, v in sc.items()}
        else:
            write_state["size_counts"] = {}
        _dump_state()

    if _time_exceeded():
        return _exit_incomplete(
            "Max runtime reached before matrix materialization; "
            "checkpoint saved, will resume in next job."
        )

    # ── Materialise all_packed ONCE to a side .npy file we can mmap.
    # This means the in-RAM dicts can be released for the rest of phase 2.
    if not all_packed_path.exists():
        if not pid_to_bits:
            raise RuntimeError(
                "pid_to_bits is empty AND no cached all_packed.npy: "
                "cannot rebuild packed matrix."
            )
        print(
            f"[INFO] Building {prefix}.all_packed.npy "
            f"({n_patterns} patterns x {pid_to_bits[sorted_pids[0]].shape[0]} bytes)...",
            flush=True,
        )
        _tmp_packed = np.vstack([pid_to_bits[pid] for pid in sorted_pids])
        np.save(all_packed_path, _tmp_packed)
        del _tmp_packed
        gc.collect()
        size_gb = all_packed_path.stat().st_size / 1024**3
        print(f"[INFO] Saved all_packed.npy ({size_gb:.2f} GB)", flush=True)

    # ── Drop the big in-RAM dicts. Pattern_map / pattern_stats are already on
    # disk; size_counts is now in write_state; all_packed is on disk.
    if pid_to_bits or pid_to_unitigs or sig_to_pid or pid_to_prev:
        pid_to_bits.clear()
        pid_to_unitigs.clear()
        sig_to_pid.clear()
        pid_to_prev.clear()
        gc.collect()
        write_state["dicts_freed"] = True
        _dump_state()
        print(
            "[INFO] Released pid_to_bits / pid_to_unitigs / sig_to_pid / "
            "pid_to_prev (no longer needed; checkpoint shrunk).",
            flush=True,
        )

    # mmap, so we never load the full 28+ GB packed matrix into RAM.
    all_packed_mm = np.load(all_packed_path, mmap_mode="r")
    print(
        f"[INFO] all_packed memmap: shape={all_packed_mm.shape}, "
        f"dtype={all_packed_mm.dtype}",
        flush=True,
    )

    if write_state["stage"] == "rtab":
        ok, next_idx = _write_rtab_stream(
            patterns_rtab,
            sorted_pids=sorted_pids,
            all_packed=all_packed_mm,
            n_samples=n_samples,
            sample_names=sample_names,
            write_chunk_rows=10_000,
            time_check=_time_exceeded,
            progress_label="writing patterns.rtab",
            start_row=int(write_state.get("rtab_row_idx", 0)),
            append=int(write_state.get("rtab_row_idx", 0)) > 0,
        )
        write_state["rtab_row_idx"] = next_idx
        if not ok:
            return _exit_incomplete(
                "Max runtime reached while writing patterns.rtab; "
                "checkpoint saved, will resume in next job."
            )
        write_state["stage"] = "ml"
        _dump_state()

    if write_state["stage"] == "ml":
        ok, next_idx = _write_ml_stream(
            ml_matrix,
            sample_names=sample_names,
            sorted_pids=sorted_pids,
            all_packed=all_packed_mm,
            n_samples=n_samples,
            write_chunk_rows=100,
            time_check=_time_exceeded,
            progress_label="writing patterns.samples.tsv",
            start_row=int(write_state.get("ml_row_idx", 0)),
            append=int(write_state.get("ml_row_idx", 0)) > 0,
        )
        write_state["ml_row_idx"] = next_idx
        if not ok:
            return _exit_incomplete(
                "Max runtime reached while writing patterns.samples.tsv; "
                "checkpoint saved, will resume in next job."
            )
        write_state["stage"] = "sparse_long" if write_sparse_long else "gzip"
        _dump_state()

    if write_sparse_long and write_state["stage"] == "sparse_long":
        ok = _write_sparse_long_resume(
            sparse_long_plain,
            sorted_pids=sorted_pids,
            all_packed=all_packed_mm,
            n_samples=n_samples,
            sample_names=sample_names,
            state=write_state,
            time_check=_time_exceeded,
        )
        if not ok:
            return _exit_incomplete(
                "Max runtime reached while writing sparse long; "
                "checkpoint saved, will resume in next job."
            )
        write_state["stage"] = "gzip"
        _dump_state()

    if gzip_outputs and write_state["stage"] == "gzip":
        _gzip_companion(patterns_rtab, patterns_rtab_gz)
        _gzip_companion(ml_matrix, ml_matrix_gz)
        if write_sparse_long:
            _gzip_companion(sparse_long_plain, sparse_long_gz)
    if write_state["stage"] == "gzip":
        write_state["stage"] = "summary"
        _dump_state()

    if write_state["stage"] == "summary":
        size_counts = write_state.get("size_counts", {})
        with open(summary_path, "w") as out:
            out.write("Unitig -> Pattern processing summary\n")
            out.write("=" * 40 + "\n\n")
            out.write(f"Total unitigs read: {total_unitigs}\n")
            out.write(f"Non-binary rows: {nonbinary_rows}\n")
            out.write(f"Dropped (low present): {dropped_low_present}\n")
            out.write(f"Dropped (low absent): {dropped_low_absent}\n")
            out.write(f"Kept: {kept_after_filters}\n")
            out.write(f"Patterns: {n_patterns}\n\n")
            out.write("Pattern size distribution:\n")
            for k in sorted(size_counts):
                out.write(f"{k}\t{size_counts[k]}\n")
        write_state["stage"] = "done"
        _dump_state()

    done_marker.write_text(f"Completed at {time.ctime()}\n")

    # Release mmap before deleting backing files.
    try:
        del all_packed_mm
        gc.collect()
    except Exception:
        pass

    if checkpoint_path.exists():
        checkpoint_path.unlink()
    if all_packed_path.exists():
        try:
            all_packed_path.unlink()
        except Exception as e:
            print(f"[WARN] could not delete {all_packed_path}: {e}")
    if sorted_pids_path.exists():
        try:
            sorted_pids_path.unlink()
        except Exception as e:
            print(f"[WARN] could not delete {sorted_pids_path}: {e}")

    print(f"[DONE] Pattern matrix: {patterns_rtab}")
    print(f"[DONE] ML matrix: {ml_matrix}")
    print(f"[DONE] Summary: {summary_path}")
    return 0


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Filter unitigs and collapse into patterns "
                    "(streaming, checkpointable, SLURM/PBS-friendly).",
    )

    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("-o", "--outdir", required=True, type=Path)
    ap.add_argument("--min-present", type=int, default=1)
    ap.add_argument("--min-absent", type=int, default=0)
    ap.add_argument("--prefix", default="patterns")
    ap.add_argument("--force-binary", action="store_true")
    ap.add_argument("--write-sparse-long", action="store_true")
    ap.add_argument("--gzip-outputs", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=50_000,
                    help="Rows per batch (default: 50000).")
    ap.add_argument("--checkpoint-interval-sec", type=float, default=300.0,
                    help="Save checkpoint every N seconds (default: 300 = 5min).")
    ap.add_argument("--max-runtime-sec", type=float, default=None,
                    help="Exit gracefully with code 64 after N seconds "
                         "(for SLURM/PBS auto-resubmit).")
    ap.add_argument("--no-resume", action="store_true",
                    help="Ignore any existing checkpoint and start fresh.")
    ap.add_argument("--status", action="store_true",
                    help="Print checkpoint/DONE progress and exit.")
    ap.add_argument("--status-count-rows", action="store_true",
                    help="With --status, scan input to compute %% complete.")

    args = ap.parse_args()

    if args.status:
        rc = print_status(
            input_path=args.input,
            outdir=args.outdir,
            prefix=args.prefix,
            count_rows=args.status_count_rows,
        )
    else:
        rc = run(
            input_path=args.input,
            outdir=args.outdir,
            min_present=args.min_present,
            min_absent=args.min_absent,
            prefix=args.prefix,
            force_binary=args.force_binary,
            write_sparse_long=args.write_sparse_long,
            gzip_outputs=args.gzip_outputs,
            chunk_size=args.chunk_size,
            checkpoint_interval_sec=args.checkpoint_interval_sec,
            max_runtime_sec=args.max_runtime_sec,
            resume=(not args.no_resume),
        )
    sys.exit(rc)


if __name__ == "__main__":
    main()
