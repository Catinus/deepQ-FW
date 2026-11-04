"""Convert CIC23 CSV files into a fast, queryable SQLite dataset.

The converter recursively reads CSV files below a source directory and combines
all columns into one SQLite table. Original column names and values are kept,
with provenance columns for source file, source row, and source category.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import OrderedDict
from pathlib import Path
from typing import Iterator, Sequence

import pandas as pd


SOURCE_FILE_COLUMN = "__cic23_source_file"
SOURCE_ROW_COLUMN = "__cic23_source_row"
SOURCE_CATEGORY_COLUMN = "__cic23_source_category"
SOURCE_DATASET_COLUMN = "__cic23_source_dataset"
SOURCE_PROVENANCE_COLUMNS = (
    SOURCE_FILE_COLUMN,
    SOURCE_ROW_COLUMN,
    SOURCE_CATEGORY_COLUMN,
    SOURCE_DATASET_COLUMN,
)


def csv_files(root: Path) -> list[Path]:
    """Return all CSV files below root in deterministic path order."""
    return sorted(
        (path for path in root.rglob("*.csv") if path.is_file()),
        key=lambda path: str(path).lower(),
    )


def unique_columns(files: Sequence[Path], probe_rows: int = 100) -> list[str]:
    """Discover the union of columns without loading an entire source file."""
    columns: OrderedDict[str, None] = OrderedDict()
    for source in files:
        frame = pd.read_csv(source, nrows=probe_rows)
        for column in frame.columns:
            name = str(column)
            if name not in SOURCE_PROVENANCE_COLUMNS:
                columns.setdefault(name, None)
    return [*SOURCE_PROVENANCE_COLUMNS, *columns.keys()]


def infer_affinity(sample: pd.Series) -> str:
    """Choose a SQLite affinity that supports numeric or textual sample values."""
    numeric = pd.to_numeric(sample, errors="coerce")
    usable = sample.notna().sum()
    if usable == 0:
        return "TEXT"
    if usable and numeric.notna().sum() / usable >= 0.98:
        return "REAL"
    return "TEXT"


def quote_identifier(identifier: str) -> str:
    """Quote an identifier for safe use in SQLite SQL."""
    return '"' + identifier.replace('"', '""') + '"'


def chunks(source: Path, chunk_size: int) -> Iterator[tuple[int, pd.DataFrame]]:
    """Yield CSV chunks with one-based source-row numbers."""
    offset = 1
    for frame in pd.read_csv(source, chunksize=chunk_size, low_memory=False):
        yield offset, frame
        offset += len(frame)


def add_column(connection: sqlite3.Connection, column: str, affinity: str) -> None:
    """Add a discovered CSV column to the common flows table if needed."""
    connection.execute(
        f"ALTER TABLE flows ADD COLUMN {quote_identifier(column)} {affinity}"
    )


def source_root_for(source: Path, source_roots: Sequence[Path]) -> Path:
    """Return the configured root containing a source file."""
    source = source.resolve()
    matches = [root.resolve() for root in source_roots if source.is_relative_to(root.resolve())]
    if not matches:
        raise ValueError(f"CSV file is outside all source roots: {source}")
    return max(matches, key=lambda root: len(root.parts))


def convert(files: Sequence[Path], output: Path, source_roots: Sequence[Path], chunk_size: int) -> dict[str, object]:
    """Convert files from multiple roots into one SQLite database."""
    if not files:
        raise ValueError(f"No CSV files found below {', '.join(map(str, source_roots))}")

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    columns = unique_columns(files)
    samples: dict[str, list[pd.Series]] = {column: [] for column in columns}
    for source in files:
        frame = pd.read_csv(source, nrows=1000, low_memory=False)
        for column in frame.columns:
            if str(column) in samples:
                samples[str(column)].append(frame[column])

    affinities = {
        column: infer_affinity(pd.concat(values, ignore_index=True)) if values else "TEXT"
        for column, values in samples.items()
    }
    affinities[SOURCE_FILE_COLUMN] = "TEXT"
    affinities[SOURCE_ROW_COLUMN] = "INTEGER"
    affinities[SOURCE_CATEGORY_COLUMN] = "TEXT"
    affinities[SOURCE_DATASET_COLUMN] = "TEXT"

    connection = sqlite3.connect(output)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=MEMORY")

    definitions = ", ".join(
        f"{quote_identifier(column)} {affinities[column]}"
        for column in columns
    )
    connection.execute(f"CREATE TABLE flows (id INTEGER PRIMARY KEY, {definitions})")
    connection.execute(
        "CREATE TABLE conversion_sources ("
        "path TEXT PRIMARY KEY, relative_path TEXT NOT NULL, category TEXT NOT NULL, "
        "dataset TEXT NOT NULL, rows INTEGER NOT NULL, columns_json TEXT NOT NULL)"
    )

    total_rows = 0
    converted: list[dict[str, object]] = []
    try:
        connection.execute("BEGIN")
        for source in files:
            source = source.resolve()
            frame_columns = [str(column) for column in pd.read_csv(source, nrows=0).columns]
            source_root = source_root_for(source, source_roots)
            relative_source = source.relative_to(source_root)
            category = relative_source.parts[0] if source.parent != source_root else "root"
            dataset = source_root.name
            source_rows = 0
            relative = relative_source.as_posix()

            for start_row, chunk in chunks(source, chunk_size):
                insert_columns = [*SOURCE_PROVENANCE_COLUMNS, *frame_columns]
                placeholders = ", ".join("?" for _ in insert_columns)
                insert_sql = (
                    f"INSERT INTO flows ({', '.join(quote_identifier(column) for column in insert_columns)}) "
                    f"VALUES ({placeholders})"
                )
                rows = []
                for offset, values in enumerate(chunk.itertuples(index=False, name=None)):
                    source_values = dict(zip(frame_columns, values))
                    row_values = (
                        relative,
                        start_row + offset,
                        category,
                        dataset,
                        *(source_values.get(column) for column in frame_columns),
                    )
                    rows.append(row_values)
                    source_rows += 1

                connection.executemany(insert_sql, rows)

            connection.execute(
                "INSERT INTO conversion_sources VALUES (?, ?, ?, ?, ?, ?)",
                (str(source), relative, category, dataset, source_rows, json.dumps(frame_columns)),
            )
            total_rows += source_rows
            converted.append({"file": relative, "rows": source_rows})
        connection.commit()

        connection.execute(
            f"CREATE INDEX idx_flows_source ON flows({quote_identifier(SOURCE_FILE_COLUMN)})"
        )
        connection.execute(
            f"CREATE INDEX idx_flows_category ON flows({quote_identifier(SOURCE_CATEGORY_COLUMN)})"
        )
        connection.execute(
            f"CREATE INDEX idx_flows_dataset ON flows({quote_identifier(SOURCE_DATASET_COLUMN)})"
        )
        connection.execute(
            f"CREATE INDEX idx_flows_dataset_category ON flows("
            f"{quote_identifier(SOURCE_DATASET_COLUMN)}, {quote_identifier(SOURCE_CATEGORY_COLUMN)})"
        )
        connection.execute(
            f"CREATE INDEX idx_flows_dataset_category_lower ON flows("
            f"LOWER({quote_identifier(SOURCE_DATASET_COLUMN)}), "
            f"LOWER({quote_identifier(SOURCE_CATEGORY_COLUMN)}))"
        )
        connection.execute(
            "CREATE TABLE dataset_summary AS "
            "SELECT __cic23_source_dataset AS dataset, "
            "__cic23_source_category AS category, COUNT(*) AS rows "
            "FROM flows GROUP BY __cic23_source_dataset, __cic23_source_category"
        )
        connection.execute("CREATE INDEX idx_dataset_summary_dataset ON dataset_summary(dataset)")
        connection.execute("ANALYZE")
        connection.commit()
    except Exception:
        connection.rollback()
        connection.close()
        raise

    connection.close()

    manifest = {
        "format": "sqlite3",
        "source_roots": [str(root.resolve()) for root in source_roots],
        "database": str(output.resolve()),
        "files": len(files),
        "rows": total_rows,
        "columns": columns,
        "provenance_columns": list(SOURCE_PROVENANCE_COLUMNS),
        "dataset_filter_column": SOURCE_DATASET_COLUMN,
        "category_filter_column": SOURCE_CATEGORY_COLUMN,
        "converted_files": converted,
    }
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert all CIC23 CSV files into a single SQLite database."
    )
    parser.add_argument(
        "sources",
        nargs="*",
        type=Path,
        help=(
            "Directories recursively searched for CSV files. Defaults to "
            "CIC23/CSV and CIC23/MERGED_CSV."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("CIC23/cic23.sqlite3"),
        help="Output SQLite database path",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="CSV rows read into memory at a time",
    )
    args = parser.parse_args()

    source_roots = args.sources or [Path("CIC23/CSV"), Path("CIC23/MERGED_CSV")]
    for source in source_roots:
        if not source.is_dir():
            parser.error(f"Source directory does not exist: {source}")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be at least 1")

    files = list(dict.fromkeys(path for source in source_roots for path in csv_files(source)))
    manifest = convert(files, args.output, source_roots, args.chunk_size)
    print(f"Converted {manifest['files']} files and {manifest['rows']} rows")
    print(f"Database: {manifest['database']}")
    print(f"Manifest: {args.output.with_suffix(args.output.suffix + '.manifest.json')}")


if __name__ == "__main__":
    main()
