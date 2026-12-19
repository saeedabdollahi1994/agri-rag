import json
from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

Text = Annotated[str, Field(pattern=r"\S")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]

TOPICS = (
    "planting",
    "irrigation",
    "soil_nutrition",
    "pests",
    "diseases",
    "harvest_yield",
)

def text_sha256(text: Text) -> Digest:
    return sha256(text.encode("utf-8")).hexdigest()

class Record(BaseModel):
    model_config = ConfigDict(strict=True,extra="forbid")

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
    role : Literal["primary","related"]
    heading : Text
    canonical_doc_id : Text
    start_char : int= Field(ge=0)
    end_char : int= Field(gt=0)
    text_sha256 : Digest
    source_id : Text
    source_ids : list[Text] = Field(min_length=1)
    source_url : HttpUrl
    source_section : Text
    evidence_scope : Text | None = None

    def check_text(self,text : Text) -> None:
        if not self.start_char < self.end_char <= len(text):
            raise ValueError(f"Invalid offset for {self.canonical_doc_id}")
        part = text[self.start_char:self.end_char]
        if part.splitlines()[0]!=self.heading:
            raise ValueError(f"Heading mismatch for {self.canonical_doc_id}")
        if text_sha256(part) != self.text_sha256:
            raise ValueError(f"Text hash mismatch for {self.canonical_doc_id}")

    def reference(self) -> dict:
        return self.model_dump(
            exclude={"role", "start_char", "end_char"}
        )

class Document(Record):
    doc_id : Text
    crop : Text
    crop_fa : Text
    language : Literal["fa"]
    version : Literal["2.0"]
    content_type: Literal["thematic_dossier"]
    topic : Text
    topic_fa : Text
    title : Text
    keywords : list[Text] = Field(min_length=1)
    case : Text
    text : Text
    word_count : int = Field(gt=0)
    text_sha256 : Digest
    sections : list[Section] = Field(min_length=3,max_length=3)
    source_title : Text
    source_url : HttpUrl
    source_section : Text
    source_section_type : Text
    source_ids : list[Text] = Field(min_length=1)
    sources : list[Source] = Field(min_length=1)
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
            raise ValueError(f"Invalid topic {self.topic}")

        if text_sha256(self.text) != self.text_sha256:
            raise ValueError(f"Text hash mismatch for {self.doc_id}")

        if self.case not in self.text:
            raise ValueError(f"Case not found in text for {self.doc_id}")

        main, second, third = self.sections

        if (main.role, second.role, third.role) != (
            "primary", "related", "related"
        ):
            raise ValueError(f"Invalid section roles for {self.doc_id}")

        if main.canonical_doc_id != self.doc_id or main.heading != self.title:
            raise ValueError(f"Primary section mismatch for {self.doc_id}")

        if len({s.canonical_doc_id for s in self.sections}) != 3:
            raise ValueError(f"Repeated section in {self.doc_id}")

        if main.end_char > second.start_char or second.end_char > third.start_char:
            raise ValueError(f"Overlapping sections in {self.doc_id}")

        for section in self.sections:
            section.check_text(self.text)

        self.check_sources()

        return self

    def check_sources(self) -> None:

        sources = {s.source_id: s for s in self.sources}

        used = {
            key
            for section in self.sections
            for key in section.source_ids
        }

        if len(sources) != len(self.sources) or len(used) != len(self.source_ids):
            raise ValueError(
                f"Duplicate or missing source IDs in {self.doc_id}"
            )

        if set(sources) != used or set(self.source_ids) != used:
            raise ValueError(
                f"Document and section source IDs disagree in {self.doc_id}"
            )

        for section in self.sections:

            if len(set(section.source_ids)) != len(section.source_ids):
                raise ValueError(
                    f"Repeated source ID in {section.canonical_doc_id}"
                )

            if section.source_id not in section.source_ids:
                raise ValueError(
                    f"Missing primary source ID in {section.canonical_doc_id}"
                )

            if sources[section.source_id].url != section.source_url:
                raise ValueError(
                    f"Section URL mismatch in {section.canonical_doc_id}"
                )

        main = self.sections[0]
        source = sources[main.source_id]

        if main.evidence_scope != self.evidence_scope:
            raise ValueError(
                f"Primary evidence scope mismatch in {self.doc_id}"
            )

        if self.source_section != main.source_section or self.source_url != source.url:
            raise ValueError(
                f"Primary source section or URL mismatch in {self.doc_id}"
            )

        if (self.source_title, self.publisher, self.region) != (
            source.title, source.publisher, source.region
        ):
            raise ValueError(
                f"Primary source metadata mismatch in {self.doc_id}"
            )

class ExtractedSection(Record):
    doc_id: Text
    crop: Text
    crop_fa: Text
    topic: Text
    topic_fa: Text
    title: Text
    text: Text
    text_sha256: Digest

    keywords: list[Text] = Field(min_length=1)

    sources: list[Source] = Field(min_length=1)

    related_doc_ids: list[Text] = Field(
        min_length=2,
        max_length=2
    )

    cultivar: Text | None = None
    cultivar_fa: Text | None = None
    evidence_scope: Text | None = None    