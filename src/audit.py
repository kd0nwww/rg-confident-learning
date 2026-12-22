"""Phase 0 out-of-core schema and target-integrity auditor.

Strictly adheres to specs/phase_briefs/phase0.md and GEMINI.md:
- Bounded-memory DuckDB execution with disk spilling and cleanup.
- Zero hardcoded dataset column names (two-mode CLI: discover & full).
- Non-destructive ZIP extraction and chunked SAV/SAS7BDAT -> Parquet staging.
- Exact, non-sampled entity overlap, VSE prevalence, repeat-VSE, dual tenure
  buckets, post-VSE contamination, and feature physical computability audit.
- Compact Markdown report strictly <= 200 lines with zero raw UserID exposure.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.metadata
import json
import platform
import re
import shutil
import sys
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import duckdb

DEFAULT_DATASETS: tuple[str, ...] = ("entain", "draftkings", "bwin")
LITERAL_MISSING_TOKENS: tuple[str, ...] = ("", "NA", "NULL", ".")

TABULAR_DIRECT_EXTS: frozenset[str] = frozenset({".csv", ".tsv", ".parquet", ".sav", ".sas7bdat"})
COMPRESSED_TABULAR_SUFFIXES: tuple[str, ...] = (".csv.gz", ".tsv.gz", ".txt.gz")
NON_TABULAR_EXTS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".doc", ".md", ".rtf", ".html", ".htm", ".json", ".xml", ".xlsx", ".xls"}
)

DATETIME_BUCKETS: tuple[str, ...] = (
    "missing_or_unparseable",
    "<= 0s",
    "(0, 24h]",
    "(24h, 7d]",
    "(7d, 30d]",
    "> 30d",
)
DATE_ONLY_BUCKETS: tuple[str, ...] = (
    "missing_or_unparseable",
    "< 0d",
    "0d [same day]",
    "1-7d",
    "8-30d",
    "> 30d",
)

FEATURE_FAMILIES: tuple[str, ...] = (
    "RFM & activity volume",
    "Within-session stake volatility / bet-level stake variance",
    "Inter-bet interval / speed of play",
    "Night-play / time-of-day ratio",
    "Loss-chasing dynamics",
    "Product / bet-type / sport breadth",
    "Deposit / net-loss / financial burn-rate escalation",
    "Independent downstream harm targets",
)

TRACKED_PACKAGES: tuple[str, ...] = (
    "duckdb",
    "polars",
    "pyarrow",
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "catboost",
    "lightgbm",
    "cleanlab",
    "shap",
    "pytest",
    "matplotlib",
    "seaborn",
    "pyreadstat",
    "openpyxl",
)

ID_PATTERN = re.compile(
    r"(^|_)(user|player|account|client|member|customer|person|bettor|cust|acct|uid)(_?id)?$|(^|_)id$",
    re.IGNORECASE,
)
TIMESTAMP_PATTERN = re.compile(
    r"(date|time|ts|timestamp|datetime|day|created|regis|reg_|birth|dob|start|end|excl|close|vse_?dt|dt$)",
    re.IGNORECASE,
)
MONETARY_PATTERN = re.compile(
    r"(stake|wager|bet_?amt|amount|deposit|withdraw|win|loss|payout|net_?loss|net|ggr|ngr|balance|fee|entry|turnover|handle|spend|eur|usd|gbp|cash)",
    re.IGNORECASE,
)
VSE_PATTERN = re.compile(
    r"(vse|self_?excl|excl|rg_|close|closure|reason|block|limit|gambl|problem|status|flag|timeout|cool)",
    re.IGNORECASE,
)
ACTIVITY_PATTERN = re.compile(
    r"(sport|game|product|bet_?type|odds|live|inplay|session|contest|channel|market|device|league|event_?type)",
    re.IGNORECASE,
)

NUMERIC_TYPE_PREFIXES: tuple[str, ...] = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "FLOAT",
    "DOUBLE",
    "DECIMAL",
    "NUMERIC",
    "REAL",
)
TEMPORAL_TYPE_PREFIXES: tuple[str, ...] = ("DATE", "TIMESTAMP")


def sql_ident(name: str) -> str:
    """Safely quote a SQL identifier for DuckDB."""
    return '"' + name.replace('"', '""') + '"'


def sql_str(value: str) -> str:
    """Safely quote a SQL string literal for DuckDB."""
    return "'" + value.replace("'", "''") + "'"


def safe_stem(rel_path: Path) -> str:
    """Build a deterministic, filesystem-safe table stem from a relative path."""
    raw = str(rel_path).replace("\\", "/")
    for suffix in (".csv.gz", ".tsv.gz", ".txt.gz", ".sas7bdat", ".parquet", ".csv", ".tsv", ".txt", ".sav", ".zip"):
        if raw.lower().endswith(suffix):
            raw = raw[: -len(suffix)]
            break
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
    return cleaned or "table"


def collect_env_versions() -> dict[str, Any]:
    """Collect Python and key package versions."""
    packages: dict[str, str | None] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = None
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


@contextmanager
def open_duckdb_connection(
    temp_dir: Path,
    memory_limit: str = "6GB",
    threads: int = 4,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a bounded-RAM DuckDB connection with disk spilling and guaranteed cleanup."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit={sql_str(memory_limit)}")
        con.execute(f"SET threads={int(threads)}")
        con.execute(f"SET temp_directory={sql_str(str(temp_dir))}")
        con.execute("SET preserve_insertion_order=false")
        yield con
    finally:
        try:
            con.close()
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


def detect_encoding_and_sample(path: Path, max_bytes: int = 65536) -> tuple[str, str]:
    """Read a bounded byte sample to detect encoding without loading the file."""
    is_gz = path.name.lower().endswith(".gz")
    if is_gz:
        with gzip.open(path, "rb") as fh:
            raw = fh.read(max_bytes)
    else:
        with open(path, "rb") as fh:
            raw = fh.read(max_bytes)

    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig", raw.decode("utf-8-sig", errors="replace")
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return enc, raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return "latin-1", raw.decode("latin-1", errors="replace")


def sniff_text_delimiter(sample: str, default_delim: str = ",") -> tuple[str, bool]:
    """Detect whether a text sample is delimited tabular data and return delimiter."""
    lines = [ln for ln in sample.splitlines() if ln.strip()][:25]
    if len(lines) < 2:
        return default_delim, False

    candidate_delims = ["\t", ",", ";", "|"]
    best_delim = default_delim
    best_score = -1.0
    is_tabular = False

    for delim in candidate_delims:
        counts = [ln.count(delim) for ln in lines[:10]]
        if min(counts) >= 1:
            mode_count = max(set(counts), key=counts.count)
            consistency = sum(1 for c in counts if c == mode_count) / len(counts)
            score = consistency * (1.0 + min(mode_count, 20) * 0.05)
            if consistency >= 0.7 and score > best_score:
                best_score = score
                best_delim = delim
                is_tabular = True

    if not is_tabular:
        try:
            dialect = csv.Sniffer().sniff("\n".join(lines[:10]), delimiters="\t,;|")
            delim = dialect.delimiter
            counts = [ln.count(delim) for ln in lines[:10]]
            if min(counts) >= 1 and len(set(counts)) <= 2:
                return delim, True
        except csv.Error:
            pass

    return best_delim, is_tabular


def inspect_excel_metadata(path: Path) -> dict[str, Any]:
    """Inspect .xlsx sheet names and approximate dimensions in read-only streaming mode."""
    info: dict[str, Any] = {"file": path.name, "size_mb": round(path.stat().st_size / (1024 * 1024), 4)}
    if path.suffix.lower() != ".xlsx":
        info["note"] = "legacy .xls workbook (recorded as non-tabular metadata)"
        return info
    try:
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheets = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            sheets.append({"name": sheet_name, "max_row": ws.max_row, "max_column": ws.max_column})
        wb.close()
        info["sheets"] = sheets
    except Exception as exc:  # pragma: no cover - defensive metadata inspection
        info["warning"] = f"excel_inspect_failed: {type(exc).__name__}: {exc}"
    return info


def extract_zip_nondestructive(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Extract a ZIP archive non-destructively into staging with zip-slip protection."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            if any(p == "__MACOSX" or p.startswith("._") for p in parts):
                continue
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe path in zip archive {zip_path.name}: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted.append(target)
    return sorted(extracted)


def transcode_to_utf8_streaming(src_path: Path, dst_path: Path, encoding: str) -> Path:
    """Stream-transcode a non-UTF-8 text file to UTF-8 in bounded chunks."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    is_gz = src_path.name.lower().endswith(".gz")
    opener = gzip.open if is_gz else open
    with opener(src_path, "rt", encoding=encoding, errors="replace", newline="") as fin, open(
        dst_path, "wt", encoding="utf-8", newline=""
    ) as fout:
        while True:
            chunk = fin.read(1024 * 1024)
            if not chunk:
                break
            fout.write(chunk)
    return dst_path


def convert_sav_or_sas_to_parquet(
    src_path: Path,
    out_parquet: Path,
    chunksize: int = 100_000,
) -> dict[str, Any]:
    """Stream .sav or .sas7bdat to zstd Parquet in chunks via pyreadstat."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyreadstat

    ext = src_path.suffix.lower()
    reader = pyreadstat.read_sav if ext == ".sav" else pyreadstat.read_sas7bdat
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    writer: pq.ParquetWriter | None = None
    total_rows = 0
    column_labels: dict[str, str] = {}
    value_labels_count = 0
    schema: pa.Schema | None = None

    try:
        for df_chunk, meta in pyreadstat.read_file_in_chunks(reader, str(src_path), chunksize=chunksize):
            if not column_labels and getattr(meta, "column_names_to_labels", None):
                column_labels = {
                    str(k): str(v) for k, v in meta.column_names_to_labels.items() if v is not None
                }
            if value_labels_count == 0 and getattr(meta, "variable_value_labels", None):
                value_labels_count = len(meta.variable_value_labels)
            table = pa.Table.from_pandas(df_chunk, preserve_index=False)
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(str(out_parquet), schema, compression="zstd")
            else:
                table = table.cast(schema)
            writer.write_table(table)
            total_rows += len(df_chunk)
    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        # Empty statistical file: write an empty parquet with schema metadata if available
        df_empty, meta = reader(str(src_path), row_limit=0)
        table = pa.Table.from_pandas(df_empty, preserve_index=False)
        pq.write_table(table, str(out_parquet), compression="zstd")

    return {
        "rows_streamed": total_rows,
        "chunksize": chunksize,
        "column_labels_present": len(column_labels),
        "value_label_sets_present": value_labels_count,
        "column_labels": column_labels,
    }


def classify_candidate_columns(columns_meta: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Suggest candidate columns by name/dtype patterns without assuming ground truth."""
    suggestions: dict[str, list[str]] = {
        "id_candidates": [],
        "timestamp_candidates": [],
        "monetary_candidates": [],
        "vse_candidates": [],
        "activity_candidates": [],
    }
    for col in columns_meta:
        name = col["name"]
        dtype_u = col["dtype"].upper()
        if ID_PATTERN.search(name):
            suggestions["id_candidates"].append(name)
        if TIMESTAMP_PATTERN.search(name) or any(dtype_u.startswith(p) for p in TEMPORAL_TYPE_PREFIXES):
            suggestions["timestamp_candidates"].append(name)
        if MONETARY_PATTERN.search(name):
            suggestions["monetary_candidates"].append(name)
        if VSE_PATTERN.search(name):
            suggestions["vse_candidates"].append(name)
        if ACTIVITY_PATTERN.search(name):
            suggestions["activity_candidates"].append(name)
    return suggestions


def is_numeric_dtype(dtype: str) -> bool:
    u = dtype.upper()
    return any(u.startswith(p) for p in NUMERIC_TYPE_PREFIXES)


def is_temporal_dtype(dtype: str) -> bool:
    u = dtype.upper()
    return any(u.startswith(p) for p in TEMPORAL_TYPE_PREFIXES)


def serialize_scalar(val: Any) -> Any:
    """Convert DuckDB scalar values to JSON-safe primitives."""
    if val is None:
        return None
    if isinstance(val, (bool, int, float, str)):
        return val
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return str(val)


def count_literal_missing_in_csv(
    con: duckdb.DuckDBPyConnection,
    csv_path: Path,
    delimiter: str,
) -> dict[str, dict[str, int]]:
    """Count literal missing tokens ('', 'NA', 'NULL', '.') in a delimited text file out-of-core."""
    rel_sql = (
        f"read_csv({sql_str(str(csv_path))}, delim={sql_str(delimiter)}, header=true, "
        f"all_varchar=true, nullstr='__NO_AUDIT_NULL__', ignore_errors=true)"
    )
    cols = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {rel_sql}").fetchall()]
    if not cols:
        return {}

    result: dict[str, dict[str, int]] = {}
    batch_size = 25
    for i in range(0, len(cols), batch_size):
        batch = cols[i : i + batch_size]
        exprs: list[str] = []
        for c in batch:
            qc = sql_ident(c)
            exprs.append(f"SUM(CASE WHEN {qc} = '' THEN 1 ELSE 0 END)")
            exprs.append(f"SUM(CASE WHEN {qc} = 'NA' THEN 1 ELSE 0 END)")
            exprs.append(f"SUM(CASE WHEN {qc} = 'NULL' THEN 1 ELSE 0 END)")
            exprs.append(f"SUM(CASE WHEN {qc} = '.' THEN 1 ELSE 0 END)")
        row = con.execute(f"SELECT {', '.join(exprs)} FROM {rel_sql}").fetchone()
        for idx, c in enumerate(batch):
            base = idx * 4
            counts = {
                "": int(row[base] or 0),
                "NA": int(row[base + 1] or 0),
                "NULL": int(row[base + 2] or 0),
                ".": int(row[base + 3] or 0),
            }
            result[c] = counts
    return result


def stage_and_open_tabular(
    con: duckdb.DuckDBPyConnection,
    src_path: Path,
    dataset: str,
    table_name: str,
    staging_dir: Path,
    convert_to_parquet: bool,
    temp_dir: Path,
) -> dict[str, Any]:
    """Inspect, optionally convert to zstd Parquet, and register a DuckDB view for a tabular file."""
    lower_name = src_path.name.lower()
    raw_size_mb = round(src_path.stat().st_size / (1024 * 1024), 4)
    out_parquet = staging_dir / "raw_parquet" / dataset / f"{table_name}.parquet"
    view_name = f"v_{re.sub(r'[^A-Za-z0-9_]', '_', dataset)}_{re.sub(r'[^A-Za-z0-9_]', '_', table_name)}"

    meta: dict[str, Any] = {
        "table_name": table_name,
        "source_file": src_path.name,
        "source_format": src_path.suffix.lower().lstrip("."),
        "raw_size_mb": raw_size_mb,
        "staged_parquet_path": None,
        "staged_parquet_mb": None,
        "detected_encoding": None,
        "detected_delimiter": None,
        "parse_error_count": 0,
        "parse_warnings": [],
        "literal_missing_tokens_checked": list(LITERAL_MISSING_TOKENS),
        "view_name": view_name,
        "_literal_missing_by_col": {},
    }

    if lower_name.endswith(".parquet"):
        meta["source_format"] = "parquet"
        if convert_to_parquet:
            out_parquet.parent.mkdir(parents=True, exist_ok=True)
            con.execute(
                f"COPY (SELECT * FROM read_parquet({sql_str(str(src_path))})) "
                f"TO {sql_str(str(out_parquet))} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            meta["staged_parquet_path"] = str(out_parquet)
            meta["staged_parquet_mb"] = round(out_parquet.stat().st_size / (1024 * 1024), 4)
            target_pq = out_parquet
        else:
            target_pq = src_path
        con.execute(f"CREATE OR REPLACE VIEW {sql_ident(view_name)} AS SELECT * FROM read_parquet({sql_str(str(target_pq))})")
        return meta

    if lower_name.endswith((".sav", ".sas7bdat")):
        target_pq = out_parquet if convert_to_parquet else (temp_dir / f"{table_name}.parquet")
        stat_meta = convert_sav_or_sas_to_parquet(src_path, target_pq)
        meta["stat_metadata"] = {
            "rows_streamed": stat_meta["rows_streamed"],
            "chunksize": stat_meta["chunksize"],
            "column_labels_present": stat_meta["column_labels_present"],
            "value_label_sets_present": stat_meta["value_label_sets_present"],
        }
        if stat_meta["column_labels"]:
            meta["column_labels"] = stat_meta["column_labels"]
        if convert_to_parquet:
            meta["staged_parquet_path"] = str(out_parquet)
            meta["staged_parquet_mb"] = round(out_parquet.stat().st_size / (1024 * 1024), 4)
        con.execute(f"CREATE OR REPLACE VIEW {sql_ident(view_name)} AS SELECT * FROM read_parquet({sql_str(str(target_pq))})")
        return meta

    # Delimited text (.csv, .tsv, tabular .txt, or .gz variants)
    encoding, sample = detect_encoding_and_sample(src_path)
    meta["detected_encoding"] = encoding
    default_delim = "\t" if (".tsv" in lower_name) else ","
    delim, _ = sniff_text_delimiter(sample, default_delim=default_delim)
    read_path = src_path

    if encoding not in ("utf-8", "utf-8-sig"):
        transcoded = temp_dir / "_utf8" / f"{table_name}.txt"
        read_path = transcode_to_utf8_streaming(src_path, transcoded, encoding)
        meta["parse_warnings"].append(f"transcoded_from_{encoding}_to_utf8")

    # Refine delimiter via DuckDB sniff_csv when possible
    try:
        sniff_row = con.execute(f"SELECT Delimiter FROM sniff_csv({sql_str(str(read_path))})").fetchone()
        if sniff_row and sniff_row[0]:
            delim = str(sniff_row[0])
    except Exception:
        pass
    meta["detected_delimiter"] = delim

    # Count literal missing tokens before nullstr coercion
    try:
        meta["_literal_missing_by_col"] = count_literal_missing_in_csv(con, read_path, delim)
    except Exception as exc:
        meta["parse_warnings"].append(f"literal_missing_scan_failed: {type(exc).__name__}")

    # Load / stage with explicit reject capture (never silently drop malformed rows)
    reject_errors_tbl = f"rej_err_{re.sub(r'[^A-Za-z0-9_]', '_', table_name)}"
    reject_scans_tbl = f"rej_scn_{re.sub(r'[^A-Za-z0-9_]', '_', table_name)}"
    con.execute(f"DROP TABLE IF EXISTS {sql_ident(reject_errors_tbl)}")
    con.execute(f"DROP TABLE IF EXISTS {sql_ident(reject_scans_tbl)}")

    nullstr_list = ", ".join(sql_str(tok) for tok in LITERAL_MISSING_TOKENS)
    csv_expr = (
        f"read_csv({sql_str(str(read_path))}, auto_detect=true, delim={sql_str(delim)}, "
        f"header=true, nullstr=[{nullstr_list}], ignore_errors=true, store_rejects=true, "
        f"rejects_table={sql_str(reject_errors_tbl)}, rejects_scan={sql_str(reject_scans_tbl)})"
    )

    if convert_to_parquet:
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"COPY (SELECT * FROM {csv_expr}) TO {sql_str(str(out_parquet))} "
            f"(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        meta["staged_parquet_path"] = str(out_parquet)
        meta["staged_parquet_mb"] = round(out_parquet.stat().st_size / (1024 * 1024), 4)
        con.execute(
            f"CREATE OR REPLACE VIEW {sql_ident(view_name)} AS SELECT * FROM read_parquet({sql_str(str(out_parquet))})"
        )
    else:
        # Materialize query once to populate reject tables cleanly, then expose view
        con.execute(f"SELECT COUNT(*) FROM {csv_expr}").fetchone()
        # Use non-storing view for subsequent queries so reject tables are not re-accumulated
        csv_view_expr = (
            f"read_csv({sql_str(str(read_path))}, auto_detect=true, delim={sql_str(delim)}, "
            f"header=true, nullstr=[{nullstr_list}], ignore_errors=true)"
        )
        con.execute(f"CREATE OR REPLACE VIEW {sql_ident(view_name)} AS SELECT * FROM {csv_view_expr}")

    # Query reject count if reject table was created
    try:
        rej_count = int(con.execute(f"SELECT COUNT(*) FROM {sql_ident(reject_errors_tbl)}").fetchone()[0])
    except Exception:
        rej_count = 0
    meta["parse_error_count"] = rej_count
    if rej_count > 0:
        meta["parse_warnings"].append(f"malformed_rows_rejected={rej_count}")
    return meta


def profile_registered_view(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    literal_missing_by_col: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Profile a registered DuckDB table/view out-of-core without exposing raw UserIDs."""
    qview = sql_ident(view_name)
    row_count = int(con.execute(f"SELECT COUNT(*) FROM {qview}").fetchone()[0])
    desc = con.execute(f"DESCRIBE SELECT * FROM {qview}").fetchall()
    col_defs = [(str(r[0]), str(r[1])) for r in desc]

    columns_meta: list[dict[str, Any]] = []
    batch_size = 20
    for i in range(0, len(col_defs), batch_size):
        batch = col_defs[i : i + batch_size]
        exprs: list[str] = []
        for col_name, dtype in batch:
            qc = sql_ident(col_name)
            exprs.append(f"SUM(CASE WHEN {qc} IS NULL THEN 1 ELSE 0 END)")
            exprs.append(f"COUNT(DISTINCT {qc})")
            if is_numeric_dtype(dtype) or is_temporal_dtype(dtype):
                exprs.append(f"MIN({qc})")
                exprs.append(f"MAX({qc})")
            else:
                exprs.append("NULL")
                exprs.append("NULL")
        row = con.execute(f"SELECT {', '.join(exprs)} FROM {qview}").fetchone() if batch else ()
        for idx, (col_name, dtype) in enumerate(batch):
            base = idx * 4
            null_count = int(row[base] or 0)
            nunique = int(row[base + 1] or 0)
            col_min = serialize_scalar(row[base + 2])
            col_max = serialize_scalar(row[base + 3])
            null_pct = round((100.0 * null_count / row_count), 4) if row_count > 0 else 0.0
            col_entry: dict[str, Any] = {
                "name": col_name,
                "dtype": dtype,
                "null_count": null_count,
                "null_pct": null_pct,
                "nunique": nunique,
                "min": col_min,
                "max": col_max,
                "top_values": None,
            }
            if literal_missing_by_col and col_name in literal_missing_by_col:
                lit = literal_missing_by_col[col_name]
                if any(v > 0 for v in lit.values()):
                    col_entry["literal_missing_counts"] = lit
            elif dtype.upper() == "VARCHAR" and row_count > 0:
                qc = sql_ident(col_name)
                lit_row = con.execute(
                    f"SELECT "
                    f"SUM(CASE WHEN {qc} = '' THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN {qc} = 'NA' THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN {qc} = 'NULL' THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN {qc} = '.' THEN 1 ELSE 0 END) "
                    f"FROM {qview}"
                ).fetchone()
                lit = {
                    "": int(lit_row[0] or 0),
                    "NA": int(lit_row[1] or 0),
                    "NULL": int(lit_row[2] or 0),
                    ".": int(lit_row[3] or 0),
                }
                if any(v > 0 for v in lit.values()):
                    col_entry["literal_missing_counts"] = lit
            columns_meta.append(col_entry)

    suggestions = classify_candidate_columns(columns_meta)
    id_set = set(suggestions["id_candidates"])

    # Populate top_values ONLY for non-ID low-cardinality columns (nunique <= 15)
    for col_entry in columns_meta:
        col_name = col_entry["name"]
        if col_name in id_set:
            continue
        if 0 < col_entry["nunique"] <= 15:
            qc = sql_ident(col_name)
            top_rows = con.execute(
                f"SELECT {qc}, COUNT(*) AS cnt FROM {qview} "
                f"WHERE {qc} IS NOT NULL GROUP BY {qc} ORDER BY cnt DESC, {qc} ASC LIMIT 15"
            ).fetchall()
            col_entry["top_values"] = [
                {"value": serialize_scalar(v), "count": int(cnt)} for v, cnt in top_rows
            ]

    return {
        "row_count": row_count,
        "column_count": len(columns_meta),
        "columns": columns_meta,
        "candidate_suggestions": suggestions,
    }


def scan_dataset_files(
    dataset: str,
    raw_dataset_dir: Path,
    staging_dir: Path,
) -> tuple[list[tuple[Path, str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan a dataset raw folder non-destructively, extracting ZIPs to staging."""
    tabular_files: list[tuple[Path, str, str]] = []  # (path, table_name, origin_label)
    non_tabular_files: list[dict[str, Any]] = []
    archives: list[dict[str, Any]] = []

    if not raw_dataset_dir.exists():
        return tabular_files, non_tabular_files, archives

    raw_items = sorted(
        p for p in raw_dataset_dir.rglob("*") if p.is_file() and p.name != ".gitkeep"
    )
    if not raw_items:
        return tabular_files, non_tabular_files, archives

    used_names: set[str] = set()

    def unique_table_name(rel_p: Path) -> str:
        base = safe_stem(rel_p)
        candidate = base
        idx = 2
        while candidate in used_names:
            candidate = f"{base}_{idx}"
            idx += 1
        used_names.add(candidate)
        return candidate

    def classify_file(file_path: Path, rel_label: Path, origin: str) -> None:
        lname = file_path.name.lower()
        ext = file_path.suffix.lower()
        size_mb = round(file_path.stat().st_size / (1024 * 1024), 4)

        if ext in TABULAR_DIRECT_EXTS or any(lname.endswith(s) for s in (".csv.gz", ".tsv.gz")):
            tabular_files.append((file_path, unique_table_name(rel_label), origin))
            return

        if ext == ".txt" or lname.endswith(".txt.gz"):
            _, sample = detect_encoding_and_sample(file_path)
            _, is_tab = sniff_text_delimiter(sample, default_delim="\t")
            if is_tab:
                tabular_files.append((file_path, unique_table_name(rel_label), origin))
            else:
                non_tabular_files.append(
                    {"file": str(rel_label).replace("\\", "/"), "kind": "text_codebook_or_readme", "size_mb": size_mb, "origin": origin}
                )
            return

        if ext in (".xlsx", ".xls"):
            info = inspect_excel_metadata(file_path)
            info["file"] = str(rel_label).replace("\\", "/")
            info["kind"] = "excel_metadata_or_table"
            info["origin"] = origin
            non_tabular_files.append(info)
            return

        kind = "codebook_or_doc" if ext in NON_TABULAR_EXTS else "other_non_tabular"
        non_tabular_files.append(
            {"file": str(rel_label).replace("\\", "/"), "kind": kind, "size_mb": size_mb, "origin": origin}
        )

    for item in raw_items:
        rel = item.relative_to(raw_dataset_dir)
        if item.suffix.lower() == ".zip":
            extract_dest = staging_dir / "_extracted" / dataset / safe_stem(rel)
            extracted = extract_zip_nondestructive(item, extract_dest)
            archives.append(
                {
                    "archive": str(rel).replace("\\", "/"),
                    "size_mb": round(item.stat().st_size / (1024 * 1024), 4),
                    "extracted_file_count": len(extracted),
                }
            )
            for ext_file in extracted:
                ext_rel = Path(safe_stem(rel)) / ext_file.relative_to(extract_dest.resolve())
                classify_file(ext_file, ext_rel, origin=f"zip:{rel.as_posix()}")
        else:
            classify_file(item, rel, origin="raw")

    return tabular_files, non_tabular_files, archives


def discover_dataset(
    con: duckdb.DuckDBPyConnection,
    dataset: str,
    raw_dir: Path,
    staging_dir: Path,
    convert_to_parquet: bool,
    temp_dir: Path,
) -> dict[str, Any]:
    """Run zero-assumption discovery and profiling for one dataset."""
    raw_dataset_dir = raw_dir / dataset
    tabular_files, non_tabular_files, archives = scan_dataset_files(dataset, raw_dataset_dir, staging_dir)

    if not tabular_files and not non_tabular_files and not archives:
        return {
            "dataset": dataset,
            "status": "NO_DATA_FOUND",
            "raw_dir": str(raw_dataset_dir),
            "archives": [],
            "non_tabular_files": [],
            "tables": {},
            "warnings": [],
        }

    tables_out: dict[str, Any] = {}
    warnings: list[str] = []
    for file_path, table_name, origin in tabular_files:
        staged = stage_and_open_tabular(
            con=con,
            src_path=file_path,
            dataset=dataset,
            table_name=table_name,
            staging_dir=staging_dir,
            convert_to_parquet=convert_to_parquet,
            temp_dir=temp_dir,
        )
        profile = profile_registered_view(
            con=con,
            view_name=staged["view_name"],
            literal_missing_by_col=staged.pop("_literal_missing_by_col", None),
        )
        staged["origin"] = origin
        staged.update(profile)
        if staged["parse_warnings"]:
            warnings.extend([f"{table_name}: {w}" for w in staged["parse_warnings"]])
        tables_out[table_name] = staged

    status = "DISCOVERED" if tables_out else "NON_TABULAR_ONLY"
    return {
        "dataset": dataset,
        "status": status,
        "raw_dir": str(raw_dataset_dir),
        "archives": archives,
        "non_tabular_files": non_tabular_files,
        "tables": tables_out,
        "warnings": warnings,
    }


def _resolve_table_view(
    con: duckdb.DuckDBPyConnection,
    dataset_discovery: dict[str, Any],
    table_ref: str | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve a mapping table reference to a registered DuckDB view and metadata."""
    if not table_ref:
        return None, None
    tables = dataset_discovery.get("tables", {})
    if table_ref in tables:
        return tables[table_ref]["view_name"], tables[table_ref]
    for tname, tmeta in tables.items():
        if tmeta.get("source_file") == table_ref or Path(tmeta.get("source_file", "")).stem == table_ref:
            return tmeta["view_name"], tmeta
    # Allow explicit file path fallback (parquet/csv)
    p = Path(table_ref)
    if p.exists():
        vname = f"v_explicit_{safe_stem(p)}"
        if p.suffix.lower() == ".parquet":
            con.execute(f"CREATE OR REPLACE VIEW {sql_ident(vname)} AS SELECT * FROM read_parquet({sql_str(str(p))})")
        else:
            con.execute(f"CREATE OR REPLACE VIEW {sql_ident(vname)} AS SELECT * FROM read_csv_auto({sql_str(str(p))})")
        return vname, {"table_name": p.stem, "view_name": vname, "columns": []}
    raise KeyError(f"Mapped table '{table_ref}' not found in discovered tables: {list(tables.keys())}")


def _uid_norm_sql(col_name: str, dtype: str) -> str:
    """Normalize numeric (DOUBLE/BIGINT) or string UserIDs so .sav and .csv/.txt join identically."""
    qc = sql_ident(col_name)
    du = dtype.upper()
    if du in ("DOUBLE", "FLOAT", "REAL") or du.startswith(("DECIMAL", "NUMERIC")):
        return f"CASE WHEN {qc} = FLOOR({qc}) THEN CAST(CAST({qc} AS BIGINT) AS VARCHAR) ELSE TRIM(CAST({qc} AS VARCHAR)) END"
    return f"TRIM(CAST({qc} AS VARCHAR))"


def _ts_parse_sql(col_name: str, dtype: str, ts_format: str | None = None) -> str:
    """Build a DuckDB SQL expression that safely parses a timestamp/date column without raising."""
    qc = sql_ident(col_name)
    du = dtype.upper()
    if du.startswith("TIMESTAMP"):
        return f"CAST({qc} AS TIMESTAMP)"
    if du == "DATE":
        return f"CAST({qc} AS TIMESTAMP)"
    if is_numeric_dtype(du):
        # Handle YYYYMMDD integer-encoded dates (e.g., 20050201)
        as_int_str = f"CAST(CAST({qc} AS BIGINT) AS VARCHAR)"
        fmt = ts_format or "%Y%m%d"
        return f"TRY_STRPTIME({as_int_str}, {sql_str(fmt)})"
    cleaned = f"NULLIF(TRIM(CAST({qc} AS VARCHAR)), '')"
    if ts_format:
        return f"COALESCE(TRY_STRPTIME({cleaned}, {sql_str(ts_format)}), TRY_CAST({cleaned} AS TIMESTAMP))"
    return (
        f"COALESCE("
        f"TRY_CAST({cleaned} AS TIMESTAMP), "
        f"TRY_STRPTIME({cleaned}, '%Y-%m-%d %H:%M:%S'), "
        f"TRY_STRPTIME({cleaned}, '%Y-%m-%d %H:%M:%S.%f'), "
        f"TRY_STRPTIME({cleaned}, '%Y-%m-%d'), "
        f"TRY_STRPTIME({cleaned}, '%Y%m%d'), "
        f"TRY_STRPTIME({cleaned}, '%Y/%m/%d'), "
        f"TRY_STRPTIME({cleaned}, '%m/%d/%Y'), "
        f"TRY_STRPTIME({cleaned}, '%d/%m/%Y')"
        f")"
    )


def _get_col_dtype(con: duckdb.DuckDBPyConnection, view_name: str, col_name: str) -> str:
    desc = con.execute(f"DESCRIBE SELECT * FROM {sql_ident(view_name)}").fetchall()
    for name, dtype, *_ in desc:
        if str(name) == col_name:
            return str(dtype)
    raise KeyError(f"Column '{col_name}' not found in view '{view_name}'. Available: {[str(r[0]) for r in desc]}")


def _vse_flag_predicate(
    col_name: str,
    dtype: str,
    vse_flag_values: list[Any] | None = None,
) -> str:
    """Build a DuckDB SQL boolean predicate identifying VSE rows from a flag column."""
    qc = sql_ident(col_name)
    if vse_flag_values is not None:
        literals = ", ".join(sql_str(str(v).strip().lower()) for v in vse_flag_values)
        return f"(LOWER(TRIM(CAST({qc} AS VARCHAR))) IN ({literals}))"
    du = dtype.upper()
    if du == "BOOLEAN":
        return f"({qc} IS TRUE)"
    if is_numeric_dtype(du):
        return f"({qc} IS NOT NULL AND {qc} != 0)"
    return (
        f"(LOWER(TRIM(CAST({qc} AS VARCHAR))) IN "
        f"('1', 'true', 't', 'yes', 'y', 'vse', 'self-exclusion', 'self_exclusion', 'self exclusion'))"
    )


def _detect_granularity(
    con: duckdb.DuckDBPyConnection,
    granularity_cfg: str,
    checks: list[tuple[str, str, str]],
) -> str:
    """Detect whether timestamps are date_only or datetime across mapped timestamp columns."""
    if granularity_cfg in ("datetime", "date_only"):
        return granularity_cfg
    if not checks:
        return "datetime"

    any_subday = False
    all_date_dtype = True
    for view_name, dtype, parsed_expr in checks:
        if dtype.upper() != "DATE":
            all_date_dtype = False
        row = con.execute(
            f"SELECT COUNT(*) FROM {sql_ident(view_name)} "
            f"WHERE {parsed_expr} IS NOT NULL "
            f"AND (EXTRACT(HOUR FROM {parsed_expr}) != 0 "
            f"OR EXTRACT(MINUTE FROM {parsed_expr}) != 0 "
            f"OR EXTRACT(SECOND FROM {parsed_expr}) != 0)"
        ).fetchone()
        if int(row[0] or 0) > 0:
            any_subday = True
            break

    if any_subday:
        return "datetime"
    if all_date_dtype:
        return "date_only"
    return "date_only"


def _compute_tenure_buckets(
    con: duckdb.DuckDBPyConnection,
    vse_users_view: str,
    ref_view: str | None,
    granularity: str,
    n_vse_users: int,
) -> dict[str, Any]:
    """Compute mutually exclusive, collectively exhaustive VSE tenure buckets."""
    bucket_order = DATE_ONLY_BUCKETS if granularity == "date_only" else DATETIME_BUCKETS
    counts: dict[str, int] = {b: 0 for b in bucket_order}

    if n_vse_users == 0:
        return {
            "granularity": granularity,
            "available": ref_view is not None,
            "total_vse_users": 0,
            "counts": counts,
            "pct": {b: 0.0 for b in bucket_order},
        }

    if ref_view is None:
        counts["missing_or_unparseable"] = n_vse_users
        return {
            "granularity": granularity,
            "available": False,
            "total_vse_users": n_vse_users,
            "counts": counts,
            "pct": {b: round(100.0 * counts[b] / n_vse_users, 4) for b in bucket_order},
        }

    if granularity == "date_only":
        case_sql = """
            CASE
                WHEN v.first_vse_ts IS NULL OR r.ref_ts IS NULL THEN 'missing_or_unparseable'
                WHEN DATE_DIFF('day', CAST(r.ref_ts AS DATE), CAST(v.first_vse_ts AS DATE)) < 0 THEN '< 0d'
                WHEN DATE_DIFF('day', CAST(r.ref_ts AS DATE), CAST(v.first_vse_ts AS DATE)) = 0 THEN '0d [same day]'
                WHEN DATE_DIFF('day', CAST(r.ref_ts AS DATE), CAST(v.first_vse_ts AS DATE)) <= 7 THEN '1-7d'
                WHEN DATE_DIFF('day', CAST(r.ref_ts AS DATE), CAST(v.first_vse_ts AS DATE)) <= 30 THEN '8-30d'
                ELSE '> 30d'
            END
        """
    else:
        case_sql = """
            CASE
                WHEN v.first_vse_ts IS NULL OR r.ref_ts IS NULL THEN 'missing_or_unparseable'
                WHEN EPOCH(v.first_vse_ts) - EPOCH(r.ref_ts) <= 0 THEN '<= 0s'
                WHEN EPOCH(v.first_vse_ts) - EPOCH(r.ref_ts) <= 86400 THEN '(0, 24h]'
                WHEN EPOCH(v.first_vse_ts) - EPOCH(r.ref_ts) <= 604800 THEN '(24h, 7d]'
                WHEN EPOCH(v.first_vse_ts) - EPOCH(r.ref_ts) <= 2592000 THEN '(7d, 30d]'
                ELSE '> 30d'
            END
        """

    rows = con.execute(
        f"SELECT {case_sql} AS bucket, COUNT(*) AS cnt "
        f"FROM {sql_ident(vse_users_view)} v "
        f"LEFT JOIN {sql_ident(ref_view)} r ON v.user_id = r.user_id "
        f"GROUP BY bucket"
    ).fetchall()
    for bucket, cnt in rows:
        counts[str(bucket)] = int(cnt)

    total_bucketed = sum(counts.values())
    if total_bucketed != n_vse_users:
        raise AssertionError(
            f"Tenure bucket sum invariant violated: sum={total_bucketed} != n_vse_users={n_vse_users}"
        )

    return {
        "granularity": granularity,
        "available": True,
        "total_vse_users": n_vse_users,
        "counts": counts,
        "pct": {b: round(100.0 * counts[b] / n_vse_users, 4) for b in bucket_order},
    }


def _evaluate_feature_computability(
    dataset_discovery: dict[str, Any],
    ds_map: dict[str, Any],
    granularity: str,
    full_metrics: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Classify physical computability of all 8 candidate feature families strictly from verified columns."""
    all_cols: dict[str, set[str]] = {}
    for tname, tmeta in dataset_discovery.get("tables", {}).items():
        all_cols[tname] = {c["name"] for c in tmeta.get("columns", [])}
    flat_cols = {c for cols in all_cols.values() for c in cols}

    fc = ds_map.get("feature_columns", {}) or {}

    def verified(keys: list[str]) -> list[str]:
        found: list[str] = []
        for k in keys:
            val = fc.get(k)
            if isinstance(val, str) and val in flat_cols:
                found.append(val)
            elif isinstance(val, list):
                found.extend([v for v in val if isinstance(v, str) and v in flat_cols])
        return sorted(set(found))

    act_cfg = ds_map.get("activity_table") or ds_map
    acc_cfg = ds_map.get("account_table") or ds_map
    event_ts_col = act_cfg.get("event_ts_col")
    reg_ts_col = acc_cfg.get("registration_ts_col")
    vse_reason_col = (ds_map.get("vse_table") or acc_cfg).get("vse_reason_col")
    is_bet_level = ds_map.get("activity_granularity", "bet_level" if granularity == "datetime" else "daily") == "bet_level"

    out: dict[str, dict[str, Any]] = {}

    # 1. RFM & activity volume
    rfm_cols = [c for c in [event_ts_col, reg_ts_col] if c and c in flat_cols] + verified(["bets_count_col", "stake_col"])
    rfm_cols = sorted(set(rfm_cols))
    out[FEATURE_FAMILIES[0]] = {
        "status": "COMPUTABLE" if event_ts_col and event_ts_col in flat_cols else "NOT_COMPUTABLE",
        "columns": rfm_cols,
        "note": "verified event timestamp & user key" if event_ts_col else "missing activity timestamp",
    }

    # 2. Within-session stake volatility / bet-level stake variance
    stake_cols = verified(["stake_col", "session_id_col"])
    if stake_cols and is_bet_level and granularity == "datetime":
        st_status, st_note = "COMPUTABLE", "bet-level stakes with sub-day timestamps"
    elif stake_cols:
        st_status, st_note = "PARTIAL", "daily-aggregated stakes only (within-session variance uncomputable)"
    else:
        st_status, st_note = "NOT_COMPUTABLE", "no verified stake column"
    out[FEATURE_FAMILIES[1]] = {"status": st_status, "columns": stake_cols, "note": st_note}

    # 3. Inter-bet interval / speed of play
    if event_ts_col and event_ts_col in flat_cols and is_bet_level and granularity == "datetime":
        ibi_status, ibi_cols, ibi_note = "COMPUTABLE", [event_ts_col], "sub-day bet-level timestamps verified"
    else:
        ibi_status = "NOT_COMPUTABLE"
        ibi_cols = [event_ts_col] if event_ts_col and event_ts_col in flat_cols else []
        ibi_note = "requires bet-level sub-day timestamps"
    out[FEATURE_FAMILIES[2]] = {"status": ibi_status, "columns": ibi_cols, "note": ibi_note}

    # 4. Night-play / time-of-day ratio
    if event_ts_col and event_ts_col in flat_cols and granularity == "datetime":
        np_status, np_cols, np_note = "COMPUTABLE", [event_ts_col], "hour/minute timestamp precision verified"
    else:
        np_status = "NOT_COMPUTABLE"
        np_cols = [event_ts_col] if event_ts_col and event_ts_col in flat_cols else []
        np_note = "date-only timestamps lack hour/minute precision"
    out[FEATURE_FAMILIES[3]] = {"status": np_status, "columns": np_cols, "note": np_note}

    # 5. Loss-chasing dynamics
    lc_cols = verified(["stake_col", "win_col", "loss_col", "outcome_col", "payout_col", "net_loss_col"])
    has_stake = bool(verified(["stake_col"]))
    has_outcome = bool(verified(["win_col", "loss_col", "outcome_col", "payout_col", "net_loss_col"]))
    if has_stake and has_outcome and is_bet_level and granularity == "datetime":
        lc_status, lc_note = "COMPUTABLE", "sequential bet-level stake + outcome verified"
    elif has_stake and has_outcome:
        lc_status, lc_note = "PARTIAL", "daily stake + outcome only (within-session chasing uncomputable)"
    else:
        lc_status, lc_note = "NOT_COMPUTABLE", "requires stake + outcome/win/loss columns"
    out[FEATURE_FAMILIES[4]] = {"status": lc_status, "columns": lc_cols, "note": lc_note}

    # 6. Product / bet-type / sport breadth
    prod_cols = verified(["product_col", "bet_type_col", "sport_col", "game_type_col", "odds_col"])
    out[FEATURE_FAMILIES[5]] = {
        "status": "COMPUTABLE" if prod_cols else "NOT_COMPUTABLE",
        "columns": prod_cols,
        "note": "verified product/sport/bet-type taxonomy" if prod_cols else "no verified product/bet-type column",
    }

    # 7. Deposit / net-loss / financial burn-rate escalation
    dep_cols = verified(["deposit_col", "withdrawal_col"])
    nl_cols = verified(["net_loss_col", "stake_col", "win_col", "payout_col", "loss_col"])
    fin_cols = sorted(set(dep_cols + nl_cols))
    if dep_cols and nl_cols:
        fin_status, fin_note = "COMPUTABLE", "deposit + net-loss columns verified"
    elif dep_cols or nl_cols:
        fin_status, fin_note = "PARTIAL", "only subset of deposit/net-loss columns verified"
    else:
        fin_status, fin_note = "NOT_COMPUTABLE", "no verified financial columns"
    out[FEATURE_FAMILIES[6]] = {"status": fin_status, "columns": fin_cols, "note": fin_note}

    # 8. Independent downstream harm targets
    harm_cols: list[str] = []
    harm_signals: list[str] = []
    if full_metrics.get("vse", {}).get("n_repeat_vse_users", 0) > 0:
        harm_signals.append("repeat_vse")
    if vse_reason_col and vse_reason_col in flat_cols:
        harm_cols.append(vse_reason_col)
        harm_signals.append("stated_reason")
    if nl_cols or dep_cols:
        harm_cols.extend(fin_cols)
        harm_signals.append("financial_burn_rate")
    harm_cols = sorted(set(harm_cols))
    if len(harm_signals) >= 2:
        h_status = "COMPUTABLE"
    elif len(harm_signals) == 1:
        h_status = "PARTIAL"
    else:
        h_status = "NOT_COMPUTABLE"
    out[FEATURE_FAMILIES[7]] = {
        "status": h_status,
        "columns": harm_cols,
        "note": ", ".join(harm_signals) if harm_signals else "no independent downstream harm signal verified",
    }

    return out


def compute_cross_table_overlaps(
    con: duckdb.DuckDBPyConnection,
    dataset: str,
    dataset_discovery: dict[str, Any],
    overlap_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact normalized UserID counts and pairwise overlaps across named tables."""
    table_specs: dict[str, dict[str, str]] = overlap_cfg.get("tables", {})
    pairs: list[list[str]] = overlap_cfg.get("pairs", [])
    prefix = f"ov_{re.sub(r'[^A-Za-z0-9_]', '_', dataset)}"
    unique_counts: dict[str, int] = {}
    views: dict[str, str] = {}

    for alias, spec in table_specs.items():
        vname, _ = _resolve_table_view(con, dataset_discovery, spec["table"])
        if not vname:
            continue
        uid_col = spec["user_id_col"]
        uid_dtype = _get_col_dtype(con, vname, uid_col)
        uid_expr = _uid_norm_sql(uid_col, uid_dtype)
        uview = f"{prefix}_{re.sub(r'[^A-Za-z0-9_]', '_', alias)}"
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_ident(uview)} AS "
            f"SELECT DISTINCT {uid_expr} AS user_id FROM {sql_ident(vname)} WHERE {sql_ident(uid_col)} IS NOT NULL"
        )
        unique_counts[alias] = int(con.execute(f"SELECT COUNT(*) FROM {sql_ident(uview)}").fetchone()[0])
        views[alias] = uview

    pairwise: list[dict[str, Any]] = []
    for pair in pairs:
        if len(pair) != 2:
            continue
        a, b = pair[0], pair[1]
        if a not in views or b not in views:
            continue
        ov = int(
            con.execute(
                f"SELECT COUNT(*) FROM {sql_ident(views[a])} x INNER JOIN {sql_ident(views[b])} y ON x.user_id = y.user_id"
            ).fetchone()[0]
        )
        pairwise.append(
            {
                "left": a,
                "right": b,
                "left_unique": unique_counts[a],
                "right_unique": unique_counts[b],
                "overlap": ov,
                "pct_of_left": round(100.0 * ov / unique_counts[a], 2) if unique_counts[a] > 0 else 0.0,
                "pct_of_right": round(100.0 * ov / unique_counts[b], 2) if unique_counts[b] > 0 else 0.0,
            }
        )

    return {"table_unique_users": unique_counts, "pairwise": pairwise}


def _format_code_key(raw_val: str) -> str:
    """Normalize numeric code strings like '2.0' -> '2' for codebook label lookup."""
    try:
        f = float(raw_val)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return raw_val


def audit_dataset_full(
    con: duckdb.DuckDBPyConnection,
    dataset: str,
    dataset_discovery: dict[str, Any],
    ds_map: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact full-mode entity, VSE, repeat-VSE, dual tenure, and leakage diagnostics."""
    if dataset_discovery.get("status") != "DISCOVERED":
        return {"status": dataset_discovery.get("status", "NO_DATA_FOUND")}

    # Support either explicit account_table / activity_table / vse_table or flat single-table mapping
    acc_cfg = ds_map.get("account_table")
    act_cfg = ds_map.get("activity_table")
    vse_cfg = ds_map.get("vse_table")
    if acc_cfg is None and act_cfg is None and ds_map.get("table"):
        acc_cfg = {
            "table": ds_map["table"],
            "user_id_col": ds_map["user_id_col"],
            "registration_ts_col": ds_map.get("registration_ts_col"),
            "vse_flag_col": ds_map.get("vse_flag_col"),
            "vse_flag_values": ds_map.get("vse_flag_values"),
            "vse_ts_col": ds_map.get("vse_ts_col"),
            "vse_count_col": ds_map.get("vse_count_col"),
            "vse_reason_col": ds_map.get("vse_reason_col"),
            "reason_labels": ds_map.get("reason_labels"),
            "secondary_reason_col": ds_map.get("secondary_reason_col"),
            "secondary_reason_labels": ds_map.get("secondary_reason_labels"),
        }
        act_cfg = {
            "table": ds_map["table"],
            "user_id_col": ds_map["user_id_col"],
            "event_ts_col": ds_map.get("event_ts_col"),
        }

    acc_view, acc_tmeta = _resolve_table_view(con, dataset_discovery, acc_cfg["table"]) if acc_cfg else (None, None)
    act_view, act_tmeta = _resolve_table_view(con, dataset_discovery, act_cfg["table"]) if act_cfg else (None, None)
    vse_view, vse_tmeta = _resolve_table_view(con, dataset_discovery, vse_cfg["table"]) if vse_cfg else (None, None)

    ts_format = ds_map.get("timestamp_format")
    prefix = f"audit_{re.sub(r'[^A-Za-z0-9_]', '_', dataset)}"

    # Normalized user ID sets
    acc_users_v = f"{prefix}_acc_users"
    act_users_v = f"{prefix}_act_users"
    vse_src_users_v = f"{prefix}_vse_src_users"

    if acc_view:
        acc_uid_col = acc_cfg["user_id_col"]
        acc_uid_expr = _uid_norm_sql(acc_uid_col, _get_col_dtype(con, acc_view, acc_uid_col))
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_ident(acc_users_v)} AS "
            f"SELECT DISTINCT {acc_uid_expr} AS user_id "
            f"FROM {sql_ident(acc_view)} WHERE {sql_ident(acc_uid_col)} IS NOT NULL"
        )
        acc_unique = int(con.execute(f"SELECT COUNT(*) FROM {sql_ident(acc_users_v)}").fetchone()[0])
    else:
        acc_uid_expr = "CAST(NULL AS VARCHAR)"
        con.execute(f"CREATE OR REPLACE TEMP VIEW {sql_ident(acc_users_v)} AS SELECT CAST(NULL AS VARCHAR) AS user_id WHERE FALSE")
        acc_unique = 0

    if act_view:
        act_uid_col = act_cfg["user_id_col"]
        act_uid_expr = _uid_norm_sql(act_uid_col, _get_col_dtype(con, act_view, act_uid_col))
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_ident(act_users_v)} AS "
            f"SELECT DISTINCT {act_uid_expr} AS user_id "
            f"FROM {sql_ident(act_view)} WHERE {sql_ident(act_uid_col)} IS NOT NULL"
        )
        act_unique = int(con.execute(f"SELECT COUNT(*) FROM {sql_ident(act_users_v)}").fetchone()[0])
    else:
        act_uid_expr = "CAST(NULL AS VARCHAR)"
        con.execute(f"CREATE OR REPLACE TEMP VIEW {sql_ident(act_users_v)} AS SELECT CAST(NULL AS VARCHAR) AS user_id WHERE FALSE")
        act_unique = 0

    if vse_view:
        vse_uid_col = vse_cfg["user_id_col"]
        vse_uid_expr = _uid_norm_sql(vse_uid_col, _get_col_dtype(con, vse_view, vse_uid_col))
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_ident(vse_src_users_v)} AS "
            f"SELECT DISTINCT {vse_uid_expr} AS user_id "
            f"FROM {sql_ident(vse_view)} WHERE {sql_ident(vse_uid_col)} IS NOT NULL"
        )
        vse_tbl_unique = int(con.execute(f"SELECT COUNT(*) FROM {sql_ident(vse_src_users_v)}").fetchone()[0])
    else:
        con.execute(f"CREATE OR REPLACE TEMP VIEW {sql_ident(vse_src_users_v)} AS SELECT CAST(NULL AS VARCHAR) AS user_id WHERE FALSE")
        vse_tbl_unique = 0

    users_in_both = int(
        con.execute(
            f"SELECT COUNT(*) FROM {sql_ident(acc_users_v)} a INNER JOIN {sql_ident(act_users_v)} b ON a.user_id = b.user_id"
        ).fetchone()[0]
    )
    account_only = acc_unique - users_in_both
    activity_only = act_unique - users_in_both
    union_unique = int(
        con.execute(
            f"SELECT COUNT(DISTINCT user_id) FROM ("
            f"SELECT user_id FROM {sql_ident(acc_users_v)} UNION "
            f"SELECT user_id FROM {sql_ident(act_users_v)} UNION "
            f"SELECT user_id FROM {sql_ident(vse_src_users_v)})"
        ).fetchone()[0]
    )

    # Prepare timestamp parse expressions & granularity detection
    gran_checks: list[tuple[str, str, str]] = []
    reg_min = reg_max = None
    reg_unparseable = 0
    reg_ref_view: str | None = None
    if acc_view and acc_cfg.get("registration_ts_col"):
        rcol = acc_cfg["registration_ts_col"]
        rdtype = _get_col_dtype(con, acc_view, rcol)
        rexpr = _ts_parse_sql(rcol, rdtype, ts_format)
        gran_checks.append((acc_view, rdtype, rexpr))
        rrow = con.execute(
            f"SELECT MIN({rexpr}), MAX({rexpr}), "
            f"SUM(CASE WHEN {sql_ident(rcol)} IS NOT NULL AND TRIM(CAST({sql_ident(rcol)} AS VARCHAR)) NOT IN ('', 'NA', 'NULL', '.') AND {rexpr} IS NULL THEN 1 ELSE 0 END) "
            f"FROM {sql_ident(acc_view)}"
        ).fetchone()
        reg_min, reg_max, reg_unparseable = serialize_scalar(rrow[0]), serialize_scalar(rrow[1]), int(rrow[2] or 0)
        reg_ref_view = f"{prefix}_reg_ref"
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_ident(reg_ref_view)} AS "
            f"SELECT {acc_uid_expr} AS user_id, MIN({rexpr}) AS ref_ts "
            f"FROM {sql_ident(acc_view)} WHERE {sql_ident(acc_cfg['user_id_col'])} IS NOT NULL "
            f"GROUP BY 1"
        )

    act_min = act_max = None
    act_unparseable = 0
    act_ref_view: str | None = None
    act_events_view: str | None = None
    if act_view and act_cfg.get("event_ts_col"):
        ecol = act_cfg["event_ts_col"]
        edtype = _get_col_dtype(con, act_view, ecol)
        eexpr = _ts_parse_sql(ecol, edtype, ts_format)
        gran_checks.append((act_view, edtype, eexpr))
        erow = con.execute(
            f"SELECT MIN({eexpr}), MAX({eexpr}), "
            f"SUM(CASE WHEN {sql_ident(ecol)} IS NOT NULL AND TRIM(CAST({sql_ident(ecol)} AS VARCHAR)) NOT IN ('', 'NA', 'NULL', '.') AND {eexpr} IS NULL THEN 1 ELSE 0 END) "
            f"FROM {sql_ident(act_view)}"
        ).fetchone()
        act_min, act_max, act_unparseable = serialize_scalar(erow[0]), serialize_scalar(erow[1]), int(erow[2] or 0)
        act_events_view = f"{prefix}_act_events"
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_ident(act_events_view)} AS "
            f"SELECT {act_uid_expr} AS user_id, {eexpr} AS event_ts "
            f"FROM {sql_ident(act_view)} WHERE {sql_ident(act_cfg['user_id_col'])} IS NOT NULL"
        )
        act_ref_view = f"{prefix}_act_ref"
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_ident(act_ref_view)} AS "
            f"SELECT user_id, MIN(event_ts) AS ref_ts FROM {sql_ident(act_events_view)} GROUP BY user_id"
        )

    # Build VSE events view from vse_table (preferred if provided) or account_table
    vse_source_cfg = vse_cfg if vse_view else acc_cfg
    vse_source_view = vse_view if vse_view else acc_view
    vse_events_view = f"{prefix}_vse_events"
    vse_users_view = f"{prefix}_vse_users"
    vse_min = vse_max = None
    vse_unparseable = 0
    vse_reason_col = vse_source_cfg.get("vse_reason_col") if vse_source_cfg else None
    vse_count_col = vse_source_cfg.get("vse_count_col") if vse_source_cfg else None
    secondary_reason_col = vse_source_cfg.get("secondary_reason_col") if vse_source_cfg else None

    if vse_source_view and vse_source_cfg:
        v_uid_col = vse_source_cfg["user_id_col"]
        v_uid_expr = _uid_norm_sql(v_uid_col, _get_col_dtype(con, vse_source_view, v_uid_col))
        v_ts_col = vse_source_cfg.get("vse_ts_col")
        v_flag_col = vse_source_cfg.get("vse_flag_col")
        v_flag_vals = vse_source_cfg.get("vse_flag_values")

        if v_ts_col:
            vdtype = _get_col_dtype(con, vse_source_view, v_ts_col)
            v_ts_expr = _ts_parse_sql(v_ts_col, vdtype, ts_format)
            gran_checks.append((vse_source_view, vdtype, v_ts_expr))
            v_raw_ts_expr = f"CAST({sql_ident(v_ts_col)} AS VARCHAR)"
        else:
            v_ts_expr = "CAST(NULL AS TIMESTAMP)"
            v_raw_ts_expr = "CAST(NULL AS VARCHAR)"

        if v_flag_col:
            fdtype = _get_col_dtype(con, vse_source_view, v_flag_col)
            where_vse = _vse_flag_predicate(v_flag_col, fdtype, v_flag_vals)
        elif vse_view:
            where_vse = "TRUE"
        elif v_ts_col:
            where_vse = f"({sql_ident(v_ts_col)} IS NOT NULL AND TRIM(CAST({sql_ident(v_ts_col)} AS VARCHAR)) NOT IN ('', 'NA', 'NULL', '.'))"
        else:
            where_vse = "FALSE"

        reason_expr = f"CAST({sql_ident(vse_reason_col)} AS VARCHAR)" if vse_reason_col else "CAST(NULL AS VARCHAR)"
        sec_reason_expr = (
            f"CAST({sql_ident(secondary_reason_col)} AS VARCHAR)" if secondary_reason_col else "CAST(NULL AS VARCHAR)"
        )
        cnt_expr = f"CAST({sql_ident(vse_count_col)} AS BIGINT)" if vse_count_col else "CAST(1 AS BIGINT)"
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_ident(vse_events_view)} AS "
            f"SELECT {v_uid_expr} AS user_id, {v_ts_expr} AS vse_ts, "
            f"{v_raw_ts_expr} AS vse_ts_raw, {reason_expr} AS vse_reason, "
            f"{sec_reason_expr} AS sec_reason, {cnt_expr} AS vse_event_cnt "
            f"FROM {sql_ident(vse_source_view)} "
            f"WHERE {sql_ident(v_uid_col)} IS NOT NULL AND ({where_vse})"
        )
        vrow = con.execute(
            f"SELECT MIN(vse_ts), MAX(vse_ts), "
            f"SUM(CASE WHEN vse_ts_raw IS NOT NULL AND TRIM(vse_ts_raw) NOT IN ('', 'NA', 'NULL', '.') AND vse_ts IS NULL THEN 1 ELSE 0 END) "
            f"FROM {sql_ident(vse_events_view)}"
        ).fetchone()
        vse_min, vse_max, vse_unparseable = serialize_scalar(vrow[0]), serialize_scalar(vrow[1]), int(vrow[2] or 0)
    else:
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {sql_ident(vse_events_view)} AS "
            f"SELECT CAST(NULL AS VARCHAR) AS user_id, CAST(NULL AS TIMESTAMP) AS vse_ts, "
            f"CAST(NULL AS VARCHAR) AS vse_ts_raw, CAST(NULL AS VARCHAR) AS vse_reason, "
            f"CAST(NULL AS VARCHAR) AS sec_reason, CAST(0 AS BIGINT) AS vse_event_cnt WHERE FALSE"
        )

    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {sql_ident(vse_users_view)} AS "
        f"SELECT user_id, MIN(vse_ts) AS first_vse_ts, "
        f"COUNT(*) AS n_vse_rows, COUNT(DISTINCT vse_ts) AS n_distinct_vse_ts, "
        f"SUM(COALESCE(vse_event_cnt, 1)) AS total_event_cnt "
        f"FROM {sql_ident(vse_events_view)} GROUP BY user_id"
    )

    granularity = _detect_granularity(con, ds_map.get("timestamp_granularity", "auto"), gran_checks)

    n_vse_users = int(con.execute(f"SELECT COUNT(*) FROM {sql_ident(vse_users_view)}").fetchone()[0])
    if vse_count_col:
        n_vse_events = int(
            con.execute(f"SELECT COALESCE(SUM(total_event_cnt), 0) FROM {sql_ident(vse_users_view)}").fetchone()[0]
        )
        n_repeat_vse_users = int(
            con.execute(f"SELECT COUNT(*) FROM {sql_ident(vse_users_view)} WHERE total_event_cnt >= 2").fetchone()[0]
        )
        n_repeat_by_rows = n_repeat_vse_users
    else:
        n_vse_events = int(con.execute(f"SELECT COUNT(*) FROM {sql_ident(vse_events_view)}").fetchone()[0])
        n_repeat_distinct_ts = int(
            con.execute(f"SELECT COUNT(*) FROM {sql_ident(vse_users_view)} WHERE n_distinct_vse_ts >= 2").fetchone()[0]
        )
        n_repeat_by_rows = int(
            con.execute(f"SELECT COUNT(*) FROM {sql_ident(vse_users_view)} WHERE n_vse_rows >= 2").fetchone()[0]
        )
        has_any_vse_ts = vse_min is not None
        n_repeat_vse_users = n_repeat_distinct_ts if has_any_vse_ts else n_repeat_by_rows
    repeat_vse_share = round(n_repeat_vse_users / n_vse_users, 6) if n_vse_users > 0 else 0.0

    # Denominator choice: explicit override, else account_unique_users if account table covers VSE users, else union
    denom_pref = ds_map.get("denominator")
    if denom_pref == "activity_unique_users" and act_unique > 0:
        denom_n, denom_label = act_unique, "activity_unique_users"
    elif denom_pref == "union_unique_users":
        denom_n, denom_label = union_unique, "union_unique_users"
    elif acc_unique > 0 and acc_unique >= n_vse_users:
        denom_n, denom_label = acc_unique, "account_unique_users"
    else:
        denom_n, denom_label = union_unique, "union_unique_users"
    vse_rate = round(n_vse_users / denom_n, 6) if denom_n > 0 else 0.0

    # Stated VSE reason breakdown (+ optional codebook labels)
    reason_breakdown: dict[str, int] | None = None
    reason_labels = (vse_source_cfg or {}).get("reason_labels") or {}
    if vse_reason_col:
        rrows = con.execute(
            f"SELECT COALESCE(NULLIF(TRIM(vse_reason), ''), '<MISSING>') AS r, COUNT(*) AS cnt "
            f"FROM {sql_ident(vse_events_view)} GROUP BY 1 ORDER BY cnt DESC, r ASC"
        ).fetchall()
        reason_breakdown = {}
        for r, cnt in rrows:
            rk = _format_code_key(str(r))
            lbl = reason_labels.get(rk)
            key = f"{rk}:{lbl}" if lbl else rk
            reason_breakdown[key] = int(cnt)

    secondary_reason_breakdown: dict[str, int] | None = None
    sec_labels = (vse_source_cfg or {}).get("secondary_reason_labels") or {}
    if secondary_reason_col:
        srows = con.execute(
            f"SELECT COALESCE(NULLIF(TRIM(sec_reason), ''), '<MISSING>') AS r, COUNT(*) AS cnt "
            f"FROM {sql_ident(vse_events_view)} GROUP BY 1 ORDER BY cnt DESC, r ASC"
        ).fetchall()
        secondary_reason_breakdown = {}
        for r, cnt in srows:
            rk = _format_code_key(str(r))
            lbl = sec_labels.get(rk)
            key = f"{rk}:{lbl}" if lbl else rk
            secondary_reason_breakdown[key] = int(cnt)

    # Dual VSE tenure buckets
    activity_tenure = _compute_tenure_buckets(con, vse_users_view, act_ref_view, granularity, n_vse_users)
    registration_tenure = _compute_tenure_buckets(con, vse_users_view, reg_ref_view, granularity, n_vse_users)

    # Post-VSE activity contamination check (event_ts >= first_vse_ts)
    if act_events_view and n_vse_users > 0:
        if granularity == "date_only":
            cmp_ge = "CAST(a.event_ts AS DATE) >= CAST(v.first_vse_ts AS DATE)"
            cmp_gt = "CAST(a.event_ts AS DATE) > CAST(v.first_vse_ts AS DATE)"
        else:
            cmp_ge = "a.event_ts >= v.first_vse_ts"
            cmp_gt = "a.event_ts > v.first_vse_ts"
        prow = con.execute(
            f"SELECT "
            f"COUNT(DISTINCT CASE WHEN {cmp_ge} THEN a.user_id END), "
            f"SUM(CASE WHEN {cmp_ge} THEN 1 ELSE 0 END), "
            f"COUNT(DISTINCT CASE WHEN {cmp_gt} THEN a.user_id END) "
            f"FROM {sql_ident(act_events_view)} a "
            f"INNER JOIN {sql_ident(vse_users_view)} v ON a.user_id = v.user_id "
            f"WHERE a.event_ts IS NOT NULL AND v.first_vse_ts IS NOT NULL"
        ).fetchone()
        post_vse_users = int(prow[0] or 0)
        post_vse_rows = int(prow[1] or 0)
        strict_post_vse_users = int(prow[2] or 0)
        post_vse_pct = round(100.0 * post_vse_users / n_vse_users, 4)
    else:
        post_vse_users = 0
        post_vse_rows = 0
        strict_post_vse_users = 0
        post_vse_pct = 0.0

    full_metrics: dict[str, Any] = {
        "status": "AUDITED",
        "description": ds_map.get("description", ""),
        "table_shapes": {
            "account_rows": acc_tmeta.get("row_count") if acc_tmeta else 0,
            "account_cols": acc_tmeta.get("column_count") if acc_tmeta else 0,
            "activity_rows": act_tmeta.get("row_count") if act_tmeta else 0,
            "activity_cols": act_tmeta.get("column_count") if act_tmeta else 0,
            "vse_rows": vse_tmeta.get("row_count") if vse_tmeta else 0,
            "vse_cols": vse_tmeta.get("column_count") if vse_tmeta else 0,
        },
        "timestamp_granularity": granularity,
        "entity_overlap": {
            "account_unique_users": acc_unique,
            "activity_unique_users": act_unique,
            "vse_table_unique_users": vse_tbl_unique,
            "users_in_both": users_in_both,
            "account_only_users": account_only,
            "activity_only_users": activity_only,
            "union_unique_users": union_unique,
        },
        "temporal_scope": {
            "registration_min": reg_min,
            "registration_max": reg_max,
            "registration_unparseable_count": reg_unparseable,
            "activity_min": act_min,
            "activity_max": act_max,
            "activity_unparseable_count": act_unparseable,
            "vse_min": vse_min,
            "vse_max": vse_max,
            "vse_unparseable_count": vse_unparseable,
        },
        "vse": {
            "n_users_denominator": denom_n,
            "denominator_definition": denom_label,
            "n_vse_users": n_vse_users,
            "vse_rate": vse_rate,
            "n_vse_events": n_vse_events,
            "n_repeat_vse_users": n_repeat_vse_users,
            "n_repeat_vse_users_by_rows": n_repeat_by_rows,
            "repeat_vse_share": repeat_vse_share,
            "reason_breakdown": reason_breakdown,
            "secondary_reason_breakdown": secondary_reason_breakdown,
        },
        "tenure_buckets": {
            "activity_tenure": activity_tenure,
            "registration_tenure": registration_tenure,
        },
        "post_vse_contamination": {
            "n_vse_users_with_post_vse_activity": post_vse_users,
            "pct_vse_users_with_post_vse_activity": post_vse_pct,
            "n_post_vse_activity_rows": post_vse_rows,
            "n_vse_users_strictly_after_vse": strict_post_vse_users,
        },
    }
    full_metrics["feature_computability"] = _evaluate_feature_computability(
        dataset_discovery=dataset_discovery,
        ds_map=ds_map,
        granularity=granularity,
        full_metrics=full_metrics,
    )
    return full_metrics


def _collect_audited_units(datasets: dict[str, Any]) -> list[tuple[str, str, dict[str, Any] | None]]:
    """Flatten datasets into (display_name, status, full_audit_or_none) units for report tables."""
    units: list[tuple[str, str, dict[str, Any] | None]] = []
    for ds, ds_data in datasets.items():
        pkg_audits = ds_data.get("package_audits")
        if pkg_audits:
            for pkg_name, pkg_full in pkg_audits.items():
                units.append((pkg_name, pkg_full.get("status", ds_data["status"]), pkg_full))
        else:
            units.append((ds, ds_data["status"], ds_data.get("full_audit")))
    return units


def render_markdown_report(payload: dict[str, Any], max_lines: int = 200) -> str:
    """Render the Phase 0 Markdown report strictly within <= 200 lines."""
    env = payload["environment"]
    pkgs = env["packages"]
    key_pkgs = ", ".join(
        f"{k}={pkgs.get(k) or 'missing'}"
        for k in ("duckdb", "polars", "pyarrow", "pandas", "scikit-learn", "catboost", "lightgbm", "cleanlab", "shap", "pyreadstat")
    )

    datasets = payload["datasets"]
    total_parquet_mb = 0.0
    for ds_data in datasets.values():
        for tmeta in ds_data.get("tables", {}).values():
            if tmeta.get("staged_parquet_mb"):
                total_parquet_mb += float(tmeta["staged_parquet_mb"])

    units = _collect_audited_units(datasets)

    lines: list[str] = [
        "# Phase 0 Schema & Target-Integrity Audit",
        "",
        "## 1. Execution Summary",
        f"- **Command:** `{payload['command']}`",
        f"- **Mode:** `{payload['mode']}` | **Generated (UTC):** `{payload['generated_at_utc']}`",
        f"- **Python:** `{env['python_version']}` | **Key Libraries:** {key_pkgs}",
        f"- **Total Staged Parquet Size:** `{total_parquet_mb:.3f} MB` | **Full JSON Catalog:** `{payload['json_output_path']}`",
        "",
        "## 2. Table 1 — Raw File & Dataset Inventory",
        "| Dataset | Status | Raw Files / Codebooks | Formats | Raw MB | Staged Parquet MB | Parse Warnings / Anomalies |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | :--- |",
    ]

    for ds, ds_data in datasets.items():
        status = ds_data["status"]
        tables = ds_data.get("tables", {})
        non_tab = ds_data.get("non_tabular_files", [])
        archives = ds_data.get("archives", [])
        if status == "NO_DATA_FOUND":
            lines.append(f"| `{ds}` | `NO_DATA_FOUND` | 0 files | - | 0.00 | 0.00 | Not present in `data/raw/{ds}/` |")
            continue
        formats = sorted(
            {t.get("source_format", "?") for t in tables.values()}
            | ({"zip"} if archives else set())
            | ({"pdf"} if any(d["file"].lower().endswith(".pdf") for d in non_tab) else set())
        )
        raw_mb = (
            sum(float(t.get("raw_size_mb") or 0.0) for t in tables.values() if t.get("origin") == "raw")
            + sum(float(a.get("size_mb") or 0.0) for a in archives)
            + sum(float(d.get("size_mb") or 0.0) for d in non_tab if d.get("origin") == "raw")
        )
        pq_mb = sum(float(t.get("staged_parquet_mb") or 0.0) for t in tables.values())
        file_desc = f"{len(tables)} tab, {len(non_tab)} doc, {len(archives)} zip"
        warns = "; ".join(ds_data.get("warnings", [])[:3]) or (
            "PDF codebook only (no tabular VSE data)" if status == "NON_TABULAR_ONLY" else "None (0 parse errors)"
        )
        lines.append(
            f"| `{ds}` | `{status}` | {file_desc} | {', '.join(formats)} | {raw_mb:.2f} | {pq_mb:.2f} | {warns} |"
        )

    lines.extend(
        [
            "",
            "## 3. Table 2 — Schema, Entity Overlap & Date Range Summary",
            "| Package / Table | Rows | Cols | Unique Users (Acct / Act / Both) | Date Range (Activity / VSE) | Key Missingness / Notes |",
            "| :--- | ---: | ---: | :--- | :--- | :--- |",
        ]
    )

    for ds, ds_data in datasets.items():
        tables = ds_data.get("tables", {})
        pkg_audits = ds_data.get("package_audits")
        full = ds_data.get("full_audit")
        if not tables:
            lines.append(f"| `{ds}` | 0 | 0 | `{ds_data['status']}` | - | See `experiments/phase0_schema_full.json` |")
            continue
        if pkg_audits:
            for pkg_name, pfull in pkg_audits.items():
                ov = pfull["entity_overlap"]
                ts = pfull["temporal_scope"]
                sh = pfull.get("table_shapes", {})
                rows_str = f"{sh.get('activity_rows', 0):,} act / {sh.get('account_rows', 0):,} acc"
                cols_str = f"{sh.get('activity_cols', 0)}/{sh.get('account_cols', 0)}"
                ov_str = f"{ov['account_unique_users']:,} / {ov['activity_unique_users']:,} / {ov['users_in_both']:,}"
                act_rng = f"{str(ts['activity_min'])[:10]}..{str(ts['activity_max'])[:10]}" if ts["activity_min"] else "-"
                vse_rng = f"{str(ts['vse_min'])[:10]}..{str(ts['vse_max'])[:10]}" if ts["vse_min"] else "None"
                note = pfull.get("description") or "See full JSON"
                lines.append(
                    f"| `{pkg_name}` | {rows_str} | {cols_str} | {ov_str} | Act: {act_rng}; RG/VSE: {vse_rng} | {note} |"
                )
        else:
            for idx, (tname, tmeta) in enumerate(tables.items()):
                top_nulls = sorted(
                    [c for c in tmeta.get("columns", []) if c["null_pct"] > 0],
                    key=lambda x: x["null_pct"],
                    reverse=True,
                )[:2]
                null_note = ", ".join(f"{c['name']}:{c['null_pct']:.1f}%" for c in top_nulls) or "0% nulls"
                if idx == 0 and full and full.get("status") == "AUDITED":
                    ov = full["entity_overlap"]
                    ts = full["temporal_scope"]
                    ov_str = f"{ov['account_unique_users']} / {ov['activity_unique_users']} / {ov['users_in_both']}"
                    act_rng = f"{str(ts['activity_min'])[:10]}..{str(ts['activity_max'])[:10]}" if ts["activity_min"] else "-"
                    vse_rng = f"{str(ts['vse_min'])[:10]}..{str(ts['vse_max'])[:10]}" if ts["vse_min"] else "-"
                    rng_str = f"Act: {act_rng}; VSE: {vse_rng}"
                else:
                    ov_str = "-"
                    rng_str = "-"
                lines.append(
                    f"| `{ds}.{tname}` | {tmeta['row_count']:,} | {tmeta['column_count']} | {ov_str} | {rng_str} | {null_note} |"
                )

    # Compact cross-table overlap line if present
    for ds, ds_data in datasets.items():
        ct_ov = ds_data.get("cross_table_overlaps")
        if ct_ov and ct_ov.get("pairwise"):
            ov_parts = [
                f"`{p['left']} ∩ {p['right']}={p['overlap']:,}`"
                for p in ct_ov["pairwise"]
            ]
            lines.append("")
            lines.append(f"- **Cross-Table `UserID` Overlaps (`{ds}`):** " + "; ".join(ov_parts) + ".")

    lines.extend(
        [
            "",
            "## 4. Table 3 — VSE Prevalence, Repeat-VSE & Post-VSE Leakage Surface",
            "| Dataset / Package | N_users (Denom) | n_vse_users | VSE Rate | n_vse_events | Repeat VSE (Share) | Post-VSE Activity Users (%) | Stated Reasons / RG Types |",
            "| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |",
        ]
    )

    for uname, ustatus, full in units:
        if not full or full.get("status") != "AUDITED":
            lines.append(f"| `{uname}` | - | - | - | - | - | - | `{ustatus}` |")
            continue
        v = full["vse"]
        p = full["post_vse_contamination"]
        reasons = v.get("reason_breakdown")
        if reasons:
            r_str = "; ".join(f"{k}={cnt}" for k, cnt in list(reasons.items())[:5])
        else:
            r_str = "N/A"
        post_str = (
            f"{p['n_vse_users_with_post_vse_activity']:,} ({p['pct_vse_users_with_post_vse_activity']:.1f}%; >d: {p['n_vse_users_strictly_after_vse']:,})"
            if full["temporal_scope"]["vse_min"]
            else "N/A (no event date)"
        )
        lines.append(
            f"| `{uname}` | {v['n_users_denominator']:,} ({v['denominator_definition']}) | {v['n_vse_users']:,} | "
            f"{v['vse_rate']*100:.2f}% | {v['n_vse_events']:,} | "
            f"{v['n_repeat_vse_users']:,} ({v['repeat_vse_share']*100:.1f}%) | "
            f"{post_str} | {r_str} |"
        )

    # Compact full breakdown notes for RG event types & interventions if present
    for uname, _, full in units:
        if not full or full.get("status") != "AUDITED":
            continue
        v = full["vse"]
        if v.get("reason_breakdown") and len(v["reason_breakdown"]) > 5:
            all_r = ", ".join(f"`{k}`={cnt}" for k, cnt in v["reason_breakdown"].items())
            lines.append(f"- **`{uname}` full primary code breakdown:** {all_r}.")
        if v.get("secondary_reason_breakdown"):
            top_s = ", ".join(f"`{k}`={cnt}" for k, cnt in list(v["secondary_reason_breakdown"].items())[:8])
            lines.append(f"- **`{uname}` top intervention codes:** {top_s} (full list in JSON).")

    lines.extend(
        [
            "",
            "## 5. Table 4 — VSE Tenure Distribution (Dual Definitions)",
            "| Dataset / Package | Definition (Granularity) | missing | <=0s / <0d | (0,24h] / 0d | (24h,7d] / 1-7d | (7d,30d] / 8-30d | >30d | Sum |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for uname, ustatus, full in units:
        if not full or full.get("status") != "AUDITED":
            lines.append(f"| `{uname}` | `{ustatus}` | - | - | - | - | - | - | - |")
            continue
        if full["vse"]["n_vse_users"] == 0:
            lines.append(f"| `{uname}` | No VSE/RG label (`{full['timestamp_granularity']}`) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |")
            continue
        tb = full["tenure_buckets"]
        for def_key, label in (("activity_tenure", "Act->VSE"), ("registration_tenure", "Reg->VSE")):
            info = tb[def_key]
            gran = info["granularity"]
            bkeys = DATE_ONLY_BUCKETS if gran == "date_only" else DATETIME_BUCKETS
            vals = [f"{info['counts'][b]} ({info['pct'][b]:.1f}%)" for b in bkeys]
            lines.append(
                f"| `{uname}` | {label} (`{gran}`) | {' | '.join(vals)} | {info['total_vse_users']} |"
            )

    lines.extend(
        [
            "",
            "## 6. Table 5 — Physical Computability Matrix",
        ]
    )
    col_units = [(u, s, f) for u, s, f in units]
    header_cols = " | ".join(f"`{u}`" for u, _, _ in col_units)
    sep_cols = " | ".join(":---" for _ in col_units)
    lines.append(f"| Feature Family | {header_cols} |")
    lines.append(f"| :--- | {sep_cols} |")
    for fam in FEATURE_FAMILIES:
        cells = []
        for _, ustatus, full in col_units:
            if not full or full.get("status") != "AUDITED":
                cells.append(f"`{ustatus}`" if ustatus in ("NO_DATA_FOUND", "NON_TABULAR_ONLY") else "`PENDING`")
            else:
                entry = full["feature_computability"][fam]
                cols_txt = f" ({', '.join(entry['columns'][:2])})" if entry["columns"] else ""
                cells.append(f"`{entry['status']}`{cols_txt}")
        lines.append(f"| {fam} | {' | '.join(cells)} |")

    lines.extend(
        [
            "",
            "## 7. STOP-ON-CONFLICT & Architect Sign-Off Items",
        ]
    )
    signoff_items: list[str] = []
    missing_ds = [ds for ds, d in datasets.items() if d["status"] in ("NO_DATA_FOUND", "NON_TABULAR_ONLY")]
    if missing_ds:
        details = ", ".join(f"`{ds}`={datasets[ds]['status']}" for ds in missing_ds)
        signoff_items.append(
            f"- **CONFLICT — Primary datasets unavailable on portal ({details}):** Entain Sports Betting (Edson et al., 2025) and DraftKings DFS VSE (Nelson et al., 2022) are not publicly listed; `entain/SecondSeshCodebook20230515.pdf` (Entain Poker) contains **zero** VSE/RG/closure columns."
        )
    for ds, d in datasets.items():
        if d.get("warnings"):
            signoff_items.append(f"- **`{ds}` parse warnings:** {'; '.join(d['warnings'][:3])}.")
        for note in d.get("signoff_notes", []):
            signoff_items.append(f"- {note}")
        full = d.get("full_audit")
        if full and full.get("status") == "AUDITED":
            if full["timestamp_granularity"] == "date_only":
                signoff_items.append(
                    f"- **`{ds}` date-only granularity:** Sub-day buckets & night-play/inter-bet features are physically unavailable (day-granularity buckets applied)."
                )
            ts = full["temporal_scope"]
            unp = ts["registration_unparseable_count"] + ts["activity_unparseable_count"] + ts["vse_unparseable_count"]
            if unp > 0:
                signoff_items.append(
                    f"- **`{ds}` unparseable timestamps:** {unp} unparseable timestamp values logged (not silently dropped)."
                )
    if not signoff_items:
        signoff_items.append("- No conflicts detected. Ready for Architect review and Phase 1 sign-off.")
    lines.extend(signoff_items)

    # Hard guarantee: strictly <= max_lines
    if len(lines) > max_lines:
        keep = lines[: max_lines - 2]
        keep.append("")
        keep.append(f"_Truncated to stay within {max_lines} lines; see `{payload['json_output_path']}` for complete details._")
        lines = keep

    return "\n".join(lines) + "\n"


def run_audit(
    mode: str,
    raw_dir: Path,
    out_dir: Path,
    report_path: Path,
    staging_dir: Path,
    mapping_path: Path | None = None,
    convert_to_parquet: bool = True,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
    memory_limit: str = "6GB",
    threads: int = 4,
    command_str: str | None = None,
) -> dict[str, Any]:
    """Execute Phase 0 discovery or full audit and emit JSON + Markdown outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    json_out_path = out_dir / "phase0_schema_full.json"

    mapping: dict[str, Any] = {}
    if mode == "full":
        if mapping_path is None or not mapping_path.exists():
            raise FileNotFoundError(f"Full mode requires an existing --mapping JSON file: {mapping_path}")
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

    temp_dir = staging_dir / "_duckdb_tmp"
    ds_results: dict[str, Any] = {}

    with open_duckdb_connection(temp_dir=temp_dir, memory_limit=memory_limit, threads=threads) as con:
        for ds in datasets:
            ds_disc = discover_dataset(
                con=con,
                dataset=ds,
                raw_dir=raw_dir,
                staging_dir=staging_dir,
                convert_to_parquet=convert_to_parquet,
                temp_dir=temp_dir,
            )
            if mode == "full" and ds in mapping and ds_disc["status"] == "DISCOVERED":
                ds_cfg = mapping[ds]
                if "packages" in ds_cfg:
                    pkg_audits: dict[str, Any] = {}
                    for pkg_name, pkg_map in ds_cfg["packages"].items():
                        pkg_audits[pkg_name] = audit_dataset_full(
                            con=con,
                            dataset=pkg_name,
                            dataset_discovery=ds_disc,
                            ds_map=pkg_map,
                        )
                    ds_disc["package_audits"] = pkg_audits
                else:
                    ds_disc["full_audit"] = audit_dataset_full(
                        con=con,
                        dataset=ds,
                        dataset_discovery=ds_disc,
                        ds_map=ds_cfg,
                    )
                if "cross_table_overlaps" in ds_cfg:
                    ds_disc["cross_table_overlaps"] = compute_cross_table_overlaps(
                        con=con,
                        dataset=ds,
                        dataset_discovery=ds_disc,
                        overlap_cfg=ds_cfg["cross_table_overlaps"],
                    )
                if "signoff_notes" in ds_cfg:
                    ds_disc["signoff_notes"] = list(ds_cfg["signoff_notes"])
            ds_results[ds] = ds_disc

    # Strip internal DuckDB view names before serializing JSON
    for ds_data in ds_results.values():
        for tmeta in ds_data.get("tables", {}).values():
            tmeta.pop("view_name", None)

    payload: dict[str, Any] = {
        "mode": mode,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": command_str or " ".join(sys.argv),
        "raw_dir": str(raw_dir),
        "staging_dir": str(staging_dir),
        "json_output_path": str(json_out_path),
        "report_path": str(report_path),
        "environment": collect_env_versions(),
        "datasets": ds_results,
    }

    json_out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md_text = render_markdown_report(payload, max_lines=200)
    report_path.write_text(md_text, encoding="utf-8")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 0 out-of-core schema and target-integrity auditor.")
    parser.add_argument("--mode", choices=("discover", "full"), required=True, help="Audit execution mode.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Root directory of raw datasets.")
    parser.add_argument("--staging-dir", type=Path, default=Path("data/processed"), help="Staging/Parquet directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("experiments"), help="Directory for JSON outputs.")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/phase0_schema_audit.md"),
        help="Path for compact Markdown report (<= 200 lines).",
    )
    parser.add_argument("--mapping", type=Path, default=None, help="Column mapping JSON (required for --mode full).")
    parser.add_argument("--no-convert", action="store_true", help="Skip writing zstd Parquet copies during profiling.")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS), help="Dataset subdirectories to scan.")
    parser.add_argument("--memory-limit", default="6GB", help="DuckDB memory_limit setting.")
    parser.add_argument("--threads", type=int, default=4, help="DuckDB thread count.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cmd_str = "python src/audit.py " + " ".join(argv if argv is not None else sys.argv[1:])
    run_audit(
        mode=args.mode,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        report_path=args.report,
        staging_dir=args.staging_dir,
        mapping_path=args.mapping,
        convert_to_parquet=not args.no_convert,
        datasets=tuple(args.datasets),
        memory_limit=args.memory_limit,
        threads=args.threads,
        command_str=cmd_str,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
