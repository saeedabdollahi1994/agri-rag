from collections.abc import Iterator
from pathlib import Path

from pydantic import ValidationError

from ..models import Document

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"
SUFFIX = "_documents_v2.jsonl"


def get_document_files(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(directory)

    if not directory.is_dir():
        raise NotADirectoryError(directory)

    files = sorted(
        p for p in directory.glob(f"*{SUFFIX}") if p.is_file()
    )

    if not files:
        raise FileNotFoundError(
            f"No document files in {directory}"
        )

    return files


def iter_document_lines(path: Path) -> Iterator[tuple[int, str]]:
    with path.open("r", encoding="utf-8-sig") as file:
        for number, line in enumerate(file, start=1):
            yield number, line


def load_document(line: str) -> Document:
    return Document.model_validate_json(line)


def load_documents(
    directory: Path = DEFAULT_DIR,
) -> Iterator[Document]:

    for path in get_document_files(directory):
        crop = path.name.removesuffix(SUFFIX)

        for number, line in iter_document_lines(path):
            try:
                doc = load_document(line)

            except ValidationError as error:
                raise ValueError(
                    f"{path.name}:{number} | {error}"
                ) from error

            if doc.crop != crop:
                raise ValueError(
                    f"{path.name}:{number} | Expected {crop}, got {doc.crop}"
                )

            yield doc


if __name__ == "__main__":
    total = sum(1 for _ in load_documents())
    print(f"Total documents: {total}")