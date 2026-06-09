"""
Mini SQL-ish predicate language for ``master_log.tsv``.

Used by ``explain.py --master-log <path> --where <expr>``.  We don't
want to depend on duckdb / pandasql for one optional CLI knob, so we
ship a tiny conservative parser that accepts:

    column OP value [AND/OR column OP value ...]
    column IN ('a', 'b', 'c')

with these operators::

    = == != >= <= > <  IN

Anything more elaborate is rejected — that's intentional; the goal is
"filter the master log to a handful of rows", not "SQL".
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List

import pandas as pd

log = logging.getLogger(__name__)

_VALUE_RE = re.compile(r"^\s*(?:'([^']*)'|\"([^\"]*)\"|([0-9eE.\-+]+))\s*$")
_IN_LIST_RE = re.compile(r"^\s*\(\s*(.+?)\s*\)\s*$")


def _parse_value(token: str):
    """Convert a token into a Python scalar (number or string)."""
    m = _VALUE_RE.match(token)
    if not m:
        raise ValueError(f"Cannot parse value token: {token!r}")
    s_single, s_double, num = m.groups()
    if num is not None:
        try:
            return float(num) if ("." in num or "e" in num or "E" in num) else int(num)
        except ValueError:
            return num
    return s_single if s_single is not None else s_double


def _parse_in_list(rhs: str) -> list:
    m = _IN_LIST_RE.match(rhs)
    if not m:
        raise ValueError(f"IN expects a parenthesised list, got: {rhs!r}")
    tokens = [t.strip() for t in m.group(1).split(",")]
    return [_parse_value(t) for t in tokens]


def _apply_op(series: pd.Series, op: str, value) -> pd.Series:
    op = op.lower()
    if op in ("=", "=="): return series == value
    if op == "!=":         return series != value
    if op == ">=":         return series >= value
    if op == "<=":         return series <= value
    if op == ">":          return series > value
    if op == "<":          return series < value
    if op == "in":         return series.isin(value)
    raise ValueError(f"Unsupported operator: {op!r}")


def evaluate_where(df: pd.DataFrame, expr: str) -> pd.DataFrame:
    """Return ``df`` filtered by ``expr``.  Empty / None ``expr`` is a no-op."""
    if not expr or not expr.strip():
        return df

    # Split by top-level AND / OR.  No grouping with parens — by design.
    tokens = re.split(r"\s+(AND|OR|and|or)\s+", expr)
    if len(tokens) % 2 == 0:
        raise ValueError(f"Malformed WHERE: {expr!r}")

    masks: List[pd.Series] = []
    connectors: List[str] = []
    for i, token in enumerate(tokens):
        if i % 2 == 1:
            connectors.append(token.upper())
            continue
        # Single predicate.
        # Match "col OP value" or "col IN (...)"
        m_in = re.match(r"^\s*(\w+)\s+(?i:IN)\s+(.+)$", token)
        if m_in:
            col, rhs = m_in.group(1), m_in.group(2)
            values = _parse_in_list(rhs)
            if col not in df.columns:
                raise KeyError(f"Column '{col}' not in master_log: {list(df.columns)[:10]}…")
            masks.append(df[col].astype(object).isin(values))
            continue
        m_op = re.match(r"^\s*(\w+)\s*(==|!=|>=|<=|=|>|<)\s*(.+)$", token)
        if not m_op:
            raise ValueError(f"Unrecognised predicate: {token!r}")
        col, op, val = m_op.group(1), m_op.group(2), _parse_value(m_op.group(3))
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not in master_log: {list(df.columns)[:10]}…")
        col_series = df[col]
        if isinstance(val, (int, float)):
            col_series = pd.to_numeric(col_series, errors="coerce")
        masks.append(_apply_op(col_series, op, val))

    out = masks[0]
    for conn, m in zip(connectors, masks[1:]):
        out = out & m if conn == "AND" else out | m
    return df.loc[out.fillna(False)]


def load_master_log(path: Path) -> pd.DataFrame:
    """Read ``master_log.tsv`` with conservative dtype inference."""
    df = pd.read_csv(path, sep="\t")
    return df


def select_runs(
    master_log: Path,
    where: str | None,
    top_n: int | None,
    sort_by: str = "f1",
    ascending: bool = False,
) -> pd.DataFrame:
    """Filter+sort+limit the master log into a candidate run list."""
    df = load_master_log(master_log)
    df = evaluate_where(df, where or "")
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending, kind="mergesort")
    if top_n is not None and top_n > 0:
        df = df.head(int(top_n))
    log.info(
        "  master-log filter matched %d row(s) "
        "(where=%r, top_n=%s, sort_by=%s)",
        len(df), where, top_n, sort_by,
    )
    return df


def runs_to_dirs(rows: pd.DataFrame, results_dir: Path) -> List[Path]:
    """Turn master-log rows back into run directories on disk.

    Each row has run_id/species/antibiotic/representation/model/cv_strategy
    so the directory is fully determined.  Duplicates collapsed.
    """
    cols = ["species", "antibiotic", "representation", "model", "cv_strategy", "run_id"]
    missing = [c for c in cols if c not in rows.columns]
    if missing:
        raise KeyError(f"master_log missing columns: {missing}")
    paths = []
    seen = set()
    for _, r in rows.iterrows():
        p = (Path(results_dir) / r["species"] / r["antibiotic"] / r["representation"]
             / r["model"] / r["cv_strategy"] / r["run_id"])
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        paths.append(p)
    return paths
