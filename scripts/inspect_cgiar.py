from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "cgiar"


def get_parquet_files() -> list[Path]:
    files = sorted(DATA_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No parquet files found in {DATA_DIR}"
        )

    return files


def inspect_files(files: list[Path]) -> None:
    total_rows = 0
    first_schema = pq.ParquetFile(files[0]).schema_arrow

    print("\n--- Dataset Statistics ---")

    for file in files:
        parquet = pq.ParquetFile(file)

        rows = parquet.metadata.num_rows
        columns = len(parquet.schema_arrow)
        total_rows += rows

        same_schema = parquet.schema_arrow.equals(first_schema)

        print(f"\nFile: {file.name}")
        print(f"Rows: {rows:,}")
        print(f"Columns: {columns}")
        print(f"Matching schema: {same_schema}")

    print(f"\nTotal files: {len(files)}")
    print(f"Total rows: {total_rows:,}")

    print("\n--- Dataset Schema ---")

    for field in first_schema:
        print(f"{field.name}: {field.type}")


def show_sample(file: Path) -> None:
    parquet = pq.ParquetFile(file)

    batches = parquet.iter_batches(batch_size=1)
    batch = next(batches, None)

    if batch is None:
        print("No records found.")
        return

    record = batch.to_pylist()[0]

    print("\n--- Sample Record ---")

    for key, value in record.items():
        value_text = str(value)

        if len(value_text) > 500:
            value_text = value_text[:500] + "..."

        print(f"\n{key}:")
        print(value_text)


def main() -> None:
    files = get_parquet_files()

    inspect_files(files)
    show_sample(files[0])


if __name__ == "__main__":
    main()