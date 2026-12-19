"""Validate Agri-RAG v2 documents and evaluation files. Python 3.11+, Pydantic 2."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError, model_validator

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
DOC_SUFFIX = "_documents_v2.jsonl"
EVAL_SUFFIX = "_evaluation_v2.jsonl"
TOPICS = ("planting", "irrigation", "soil_nutrition", "pests", "diseases", "harvest_yield")
PER_TOPIC = 25
QUESTION_COUNTS = {"single_document": 30, "multi_document": 12, "clarification": 4, "out_of_scope": 4}
ACTIONS = {"single_document": "answer", "multi_document": "answer",
           "clarification": "clarify", "out_of_scope": "abstain"}

Text = Annotated[str, Field(pattern=r"\S")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def text_hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Source(Record):
    source_id: Text
    title: Text
    url: HttpUrl
    publisher: Text
    region: Text
    access_basis: Text
    year: int | None = None
    supporting_pdf: HttpUrl | None = None
    cultivar_specific: bool | None = None


class Section(Record):
    role: Literal["primary", "related"]
    heading: Text
    canonical_doc_id: Text
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    text_sha256: Digest
    source_id: Text
    source_ids: list[Text] = Field(min_length=1)
    source_url: HttpUrl
    source_section: Text
    evidence_scope: Text | None = None

    def check_text(self, text: str) -> None:
        # Offsets refer to the original Python string, before normalization.
        if not self.start_char < self.end_char <= len(text):
            raise ValueError(f"Invalid offsets for {self.canonical_doc_id}")
        part = text[self.start_char:self.end_char]
        if part.splitlines()[0] != self.heading or text_hash(part) != self.text_sha256:
            raise ValueError(f"Section text mismatch for {self.canonical_doc_id}")

    def reference(self) -> dict:
        # Only the role and position may change when a section is reused.
        return self.model_dump(exclude={"role", "start_char", "end_char"})


class Document(Record):
    doc_id: Text
    crop: Text
    crop_fa: Text
    language: Literal["fa"]
    version: Literal["2.0"]
    content_type: Literal["thematic_dossier"]
    topic: Text
    topic_fa: Text
    title: Text
    keywords: list[Text] = Field(min_length=1)
    case: Text
    text: Text
    word_count: int = Field(gt=0)
    text_sha256: Digest
    sections: list[Section] = Field(min_length=3, max_length=3)
    source_title: Text
    source_url: HttpUrl
    source_section: Text
    source_section_type: Text
    source_ids: list[Text] = Field(min_length=1)
    sources: list[Source] = Field(min_length=1)
    publisher: Text
    region: Text
    review_status: Text
    scope_note: Text
    cultivar: Text | None = None
    cultivar_fa: Text | None = None
    evidence_scope: Text | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if self.topic not in TOPICS:
            raise ValueError(f"Unknown topic: {self.topic}")
        if len(self.text.split()) != self.word_count:
            raise ValueError("Incorrect word_count")
        if text_hash(self.text) != self.text_sha256:
            raise ValueError("Document SHA-256 mismatch")
        if self.case not in self.text:
            raise ValueError("Missing case in document text")

        main, second, third = self.sections
        if (main.role, second.role, third.role) != ("primary", "related", "related"):
            raise ValueError("Expected one primary section followed by two related sections")
        if main.canonical_doc_id != self.doc_id or main.heading != self.title:
            raise ValueError("Primary section does not match the document")
        if len({s.canonical_doc_id for s in self.sections}) != 3:
            raise ValueError("Repeated section")
        if main.end_char > second.start_char or second.end_char > third.start_char:
            raise ValueError("Overlapping or unordered sections")
        for section in self.sections:
            section.check_text(self.text)
        self.check_sources()
        return self

    def check_sources(self) -> None:
        sources = {s.source_id: s for s in self.sources}
        used = {key for section in self.sections for key in section.source_ids}
        if len(sources) != len(self.sources) or len(used) != len(self.source_ids):
            raise ValueError("Duplicate or missing source IDs")
        if set(sources) != used or set(self.source_ids) != used:
            raise ValueError("Document and section source IDs disagree")
        for section in self.sections:
            if len(set(section.source_ids)) != len(section.source_ids):
                raise ValueError("Repeated source ID in section")
            if section.source_id not in section.source_ids:
                raise ValueError("Missing section source ID")
            if sources[section.source_id].url != section.source_url:
                raise ValueError("Section URL differs from source catalog")
        main = self.sections[0]
        source = sources[main.source_id]
        if main.evidence_scope != self.evidence_scope:
            raise ValueError("Primary evidence scope mismatch")
        if self.source_section != main.source_section or self.source_url != source.url:
            raise ValueError("Primary source section or URL mismatch")
        if (self.source_title, self.publisher, self.region) != (source.title, source.publisher, source.region):
            raise ValueError("Primary source metadata mismatch")


class Evaluation(Record):
    question_id: Text
    crop: Text
    language: Literal["fa"]
    type: Text
    expected_action: Literal["answer", "clarify", "abstain"]
    question: Text
    reference_answer: Text
    reference_doc_ids: list[Text]
    reference_source_ids: list[Text]
    alternative_doc_ids_by_reference: dict[Text, list[Text]]
    cultivar: Text | None = None
    cultivar_fa: Text | None = None

    def check_references(self, primary: dict[str, Section], alternatives: dict[str, set[str]]) -> None:
        if ACTIONS.get(self.type) != self.expected_action:
            raise ValueError("Question type and expected action disagree")
        refs = self.reference_doc_ids
        if len(set(refs)) != len(refs) or set(refs) != set(self.alternative_doc_ids_by_reference):
            raise ValueError("Repeated references or mismatched alternative keys")
        if self.type == "single_document" and len(refs) != 1:
            raise ValueError("Expected exactly one reference")
        if self.type == "multi_document" and len(refs) < 2:
            raise ValueError("Expected at least two references")
        if self.type == "out_of_scope" and refs:
            raise ValueError("Out-of-scope questions must have no references")
        if self.type == "clarification" and not refs:
            raise ValueError("Missing clarification evidence")

        sources = set()
        for key in refs:
            if key not in primary:
                raise ValueError(f"Unknown document: {key}")
            sources.update(primary[key].source_ids)
            ids = self.alternative_doc_ids_by_reference[key]
            if len(set(ids)) != len(ids) or set(ids) != alternatives.get(key, set()):
                raise ValueError(f"Incorrect alternative documents for {key}")
        if sources != set(self.reference_source_ids) or len(sources) != len(self.reference_source_ids):
            raise ValueError("Reference sources do not match the evidence")


def read_records(path: Path, model, crop: str) -> tuple[dict, Counter]:
    """Read UTF-8 JSONL, keeping the line number for cross-reference errors."""
    records = {}
    stats = Counter()
    with path.open("rb") as stream:
        for number, line in enumerate(stream, start=1):
            location = f"{path.name}:{number}"
            if number == 1:
                line = line.removeprefix(b"\xef\xbb\xbf")
            try:
                row = model.model_validate_json(line)
                if model is Document:
                    key, prefix = row.doc_id, f"{crop}-v2-"
                else:
                    key, prefix = row.question_id, f"{crop}-v2-q"
                if row.crop != crop or not key.startswith(prefix) or not key[len(prefix):].isdigit():
                    raise ValueError(f"Wrong crop or ID: {key}")
                if key in records:
                    raise ValueError(f"Duplicate ID: {key}")
                records[key] = (location, row)
            except ValidationError as exc:
                error = exc.errors(include_input=False)[0]
                if error["type"] == "json_invalid":
                    stats["invalid_json"] += 1
                elif error["type"] == "model_type" and not error["loc"]:
                    stats["invalid_object"] += 1
                else:
                    stats["invalid_schema"] += 1
                field = ".".join(map(str, error["loc"])) or "record"
                print(f"[ERROR] {location} | {field}: {error['msg']}")
            except ValueError as exc:
                stats["invalid_schema"] += 1
                print(f"[ERROR] {location} | {exc}")
    return records, stats


def validate_file(path: Path, evaluation: Path | None) -> tuple[Counter, Counter, bool]:
    crop = path.name.removesuffix(DOC_SUFFIX)
    documents, stats = read_records(path, Document, crop)
    primary = {key: doc.sections[0] for key, (_, doc) in documents.items()}
    alternatives = defaultdict(set)
    catalog = {}
    topics = Counter()

    # Resolve links only after all primary IDs are known.
    for key, (location, doc) in documents.items():
        if any(s.source_id in catalog and catalog[s.source_id] != s for s in doc.sources):
            print(f"[ERROR] {location} | Inconsistent source metadata across documents")
            stats["invalid_reference"] += 1
            continue
        for section in doc.sections[1:]:
            target = section.canonical_doc_id
            if target not in primary or section.reference() != primary[target].reference():
                print(f"[ERROR] {location} | Missing or inconsistent reference: {target}")
                stats["invalid_reference"] += 1
                break
        else:
            stats["valid"] += 1
            topics[doc.topic] += 1
            catalog.update({s.source_id: s for s in doc.sources})
            for section in doc.sections[1:]:
                alternatives[section.canonical_doc_id].add(key)

    ok = report(path, stats, topics, {topic: PER_TOPIC for topic in TOPICS})
    if evaluation is None:
        return stats, Counter(), ok

    questions, results = read_records(evaluation, Evaluation, crop)
    types = Counter()
    for location, question in questions.values():
        try:
            question.check_references(primary, alternatives)
            results["valid"] += 1
            types[question.type] += 1
        except ValueError as exc:
            results["invalid_reference"] += 1
            print(f"[ERROR] {location} | {exc}")
    eval_ok = report(evaluation, results, types, QUESTION_COUNTS)
    return stats, results, ok and eval_ok


def report(path: Path, stats: Counter, counts: Counter, expected: dict) -> bool:
    print(f"{path.name} | Valid: {stats['valid']}/{stats.total()}")
    ok = stats["valid"] == stats.total()
    for name, value in stats.items():
        if name != "valid":
            print(f"  {name}: {value}")
    for name, target in expected.items():
        if counts[name] != target:
            print(f"[ERROR] {path.name} | {name}: expected {target}, found {counts[name]} valid")
            ok = False
    return ok


def main(directory: Path = DEFAULT_DIR, eval_dir: Path | None = None, documents_only: bool = False) -> int:
    files = sorted(p for p in directory.glob(f"*{DOC_SUFFIX}") if p.is_file())
    if not files:
        print(f"[ERROR] No *{DOC_SUFFIX} files in {directory}")
        return 1

    eval_dir = eval_dir or directory.parent / "evaluation"
    docs, questions = Counter(), Counter()
    failed = False
    for path in files:
        crop = path.name.removesuffix(DOC_SUFFIX)
        evaluation = None if documents_only else eval_dir / f"{crop}{EVAL_SUFFIX}"
        if evaluation and not evaluation.is_file():
            print(f"[ERROR] Missing evaluation file: {evaluation}")
            failed = True
            evaluation = None
        try:
            stats, results, ok = validate_file(path, evaluation)
        except OSError as exc:
            print(f"[ERROR] {exc}")
            failed = True
            continue
        docs.update(stats)
        questions.update(results)
        if not ok:
            failed = True

    if not documents_only:
        crops = {path.name.removesuffix(DOC_SUFFIX) for path in files}
        for path in eval_dir.glob(f"*{EVAL_SUFFIX}"):
            if path.name.removesuffix(EVAL_SUFFIX) not in crops:
                print(f"[ERROR] No matching documents for {path.name}")
                failed = True

    print(f"\nDocuments: {docs['valid']}/{docs.total()} valid")
    if not documents_only:
        print(f"Questions: {questions['valid']}/{questions.total()} valid")
    print("FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--eval-dir", type=Path, help="Default: evaluation next to processed")
    parser.add_argument("--documents-only", action="store_true", help="Skip evaluation checks")
    args = parser.parse_args()
    raise SystemExit(main(args.data_dir, args.eval_dir, args.documents_only))
