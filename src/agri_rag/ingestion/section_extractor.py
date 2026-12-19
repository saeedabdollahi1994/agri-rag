from collections.abc import Iterable, Iterator

from ..models import Document, ExtractedSection
from .document_loader import load_documents


def extract_primary_section(doc: Document) -> ExtractedSection:
    primary = doc.sections[0]

    text = doc.text[primary.start_char:primary.end_char]

    sources_by_id = {
        source.source_id: source for source in doc.sources
    }

    sources = [
        sources_by_id[key] for key in primary.source_ids
    ]

    related_doc_ids = [
        section.canonical_doc_id
        for section in doc.sections[1:]
    ]

    return ExtractedSection(
        doc_id=doc.doc_id,
        crop=doc.crop,
        crop_fa=doc.crop_fa,
        topic=doc.topic,
        topic_fa=doc.topic_fa,
        title=primary.heading,
        text=text,
        text_sha256=primary.text_sha256,
        keywords=doc.keywords,
        sources=sources,
        related_doc_ids=related_doc_ids,
        cultivar=doc.cultivar,
        cultivar_fa=doc.cultivar_fa,
        evidence_scope=primary.evidence_scope,
    )


def extract_sections(
    documents: Iterable[Document],
) -> Iterator[ExtractedSection]:

    for doc in documents:
        yield extract_primary_section(doc)


if __name__ == "__main__":
    sections = extract_sections(load_documents())

    total = sum(1 for _ in sections)

    print(f"Total primary sections: {total}")