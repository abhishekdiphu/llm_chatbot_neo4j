#!/usr/bin/env python3
"""Import the English Residence Act text into Neo4j as a legal hierarchy.

The importer creates LegalDocument, Chapter, Section, and Provision/Chunk
nodes. It preserves subsection text and page numbers, links provisions in
document order, and creates CITES_SECTION edges for direct section references.

Connection settings are read from NEO4J_URI, NEO4J_USERNAME,
NEO4J_PASSWORD, and NEO4J_DATABASE environment variables.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

from nbconvert import export
from neo4j import GraphDatabase


class GraphDatabaseInfo:
    def __init__(self) -> None:
       
        self.NEO4J_URI="neo4j://127.0.0.1:7687"
        self.NEO4J_USERNAME="neo4j"
        self.NEO4J_PASSWORD="password"
        self.NEO4J_DATABASE="aufenthg"

class GraphSchema:
        def __init__(self) -> None:
            self.CONSTRAINTS = [
                "CREATE CONSTRAINT aufenthg_document_id IF NOT EXISTS FOR (n:LegalDocument) REQUIRE n.document_id IS UNIQUE",
                "CREATE CONSTRAINT aufenthg_chapter_id IF NOT EXISTS FOR (n:Chapter) REQUIRE n.chapter_id IS UNIQUE",
                "CREATE CONSTRAINT aufenthg_section_id IF NOT EXISTS FOR (n:Section) REQUIRE n.section_id IS UNIQUE",
                "CREATE CONSTRAINT aufenthg_chunk_id IF NOT EXISTS FOR (n:Chunk) REQUIRE n.chunk_id IS UNIQUE",
            ]

            self.UPSERT_DOCUMENT = """
            MERGE (d:LegalDocument {document_id: $document.document_id})
            SET d += $document
            """

            self.UPSERT_CHAPTERS = """
            UNWIND $rows AS row
            MATCH (d:LegalDocument {document_id: row.document_id})
            MERGE (c:Chapter {chapter_id: row.chapter_id})
            SET c += row
            MERGE (d)-[:HAS_CHAPTER]->(c)
            """

            self.UPSERT_SECTIONS = """
            UNWIND $rows AS row
            MATCH (c:Chapter {chapter_id: row.chapter_id})
            MERGE (s:Section {section_id: row.section_id})
            SET s.section_number = row.number,
                s.title = row.title,
                s.chapter_number = row.chapter_number,
                s.page_start = row.page_start
            MERGE (c)-[:HAS_SECTION]->(s)
            """

            self.UPSERT_PROVISIONS = """
            UNWIND $rows AS row
            MATCH (d:LegalDocument {document_id: row.document_id})
            MATCH (s:Section {section_id: row.section_id})
            MERGE (p:Provision:Chunk {chunk_id: row.chunk_id})
            SET p.document_id = row.document_id,
                p.section_number = row.section_number,
                p.section_title = row.section_title,
                p.subsection_number = row.subsection_number,
                p.sequence_index = row.sequence_index,
                p.text = row.retrieval_text,
                p.provision_text = row.text,
                p.retrieval_text = row.retrieval_text,
                p.page_start = row.page_start,
                p.page_end = row.page_end,
                p.source_file = d.source_file
            MERGE (d)-[:HAS_CHUNK]->(p)
            MERGE (s)-[:HAS_PROVISION]->(p)
            """

            self.UPSERT_NEXT = """
            UNWIND $rows AS row
            MATCH (a:Chunk {chunk_id: row.from_id})
            MATCH (b:Chunk {chunk_id: row.to_id})
            MERGE (a)-[:NEXT_PROVISION]->(b)
            """

            self.UPSERT_CITATIONS = """
            UNWIND $rows AS row
            MATCH (p:Chunk {chunk_id: row.chunk_id})
            UNWIND row.cited_section_ids AS target_id
            MATCH (s:Section {section_id: target_id})
            MERGE (p)-[:CITES_SECTION]->(s)
            """

class GraphBuilder:
   
    def __init__(self) -> None:
        self.HERE = Path(__file__).resolve().parent
        self.DEFAULT_INPUT = self.HERE / "deutschland_gezetz" / "englisch_aufenthg.txt"
        self.DOCUMENT_ID = "aufenthg-english-2024-05-08"
        self.PAGE_RE = re.compile(r"^--- PAGE (\d+) ---$")
        self.CHAPTER_RE = re.compile(r"^Chapter\s+(\d+)\s*$", re.IGNORECASE)
        self.SECTION_RE = re.compile(r"^Section\s+(\d+[a-z]?)\s*$", re.IGNORECASE)
        self.ANNEX_RE = re.compile(r"^Annex(?:\s*\(.*\))?\s*$", re.IGNORECASE)
        self.SUBSECTION_RE = re.compile(r"^\((\d+[a-z]?)\)\s*(.*)$")
        self.PAGE_FOOTER_RE = re.compile(r"^Page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE)
        self.SECTION_REFERENCE_RE = re.compile(r"\bsections?\s+(\d+[a-z]?)\b", re.IGNORECASE)
        self.graph_schema = GraphSchema()
        self.databse_info = GraphDatabaseInfo()



    def read_lines(self, path: Path) -> list[tuple[str, int]]:
        """Return content lines paired with their source page number."""
        page = 1
        content: list[tuple[str, int]] = []
        with path.open("r", encoding="utf-8-sig", errors="replace") as file:
            for raw_line in file:
                line = raw_line.strip()
                page_match = self.PAGE_RE.match(line)
                if page_match:
                    page = int(page_match.group(1))
                    continue
                if not line or self.PAGE_FOOTER_RE.match(line):
                    continue
                # These running headers repeat on every extracted PDF page.
                if line.startswith("Service provided by the Federal Ministry"):
                    continue
                if line.startswith("and the Federal Office of Justice"):
                    continue
                content.append((line, page))
        return content


    def following_title(self,lines: list[tuple[str, int]], start: int) -> tuple[str, int]:
        """Get the next non-empty line as the chapter/section title."""
        i = start
        while i < len(lines) and not lines[i][0].strip():
            i += 1
        if i >= len(lines):
            return "", start
        return lines[i][0].strip(), i + 1


    def joined_text(self,lines: list[tuple[str, int]]) -> str:
        """Join PDF-wrapped lines while preserving the original wording."""
        return " ".join(line.strip() for line, _ in lines if line.strip())


    def provision_records(self,section: dict[str, Any], document_id: str) -> list[dict[str, Any]]:
        """Split a section at legal subsection markers such as (1) and (1a)."""
        body = section["body_lines"]
        segments: list[tuple[str, list[tuple[str, int]]]] = []
        current_marker: str | None = None
        current_lines: list[tuple[str, int]] = []

        def flush() -> None:
            nonlocal current_lines, current_marker
            text = self.joined_text(current_lines)
            if text:
                marker = current_marker or "body"
                segments.append((marker, current_lines.copy()))
            current_lines = []

        for line, page in body:
            match = self.SUBSECTION_RE.match(line)
            if match:
                flush()
                current_marker = match.group(1)
                remainder = match.group(2).strip()
                current_lines = [(f"({current_marker}) {remainder}".strip(), page)]
            else:
                current_lines.append((line, page))
        flush()

        records: list[dict[str, Any]] = []
        section_id = f"{document_id}:section:{section['number']}"
        for index, (marker, segment_lines) in enumerate(segments):
            text = self.joined_text(segment_lines)
            if not text:
                continue
            subsection = marker if marker != "body" else ""
            chunk_id = f"{section_id}:subsection:{marker}"
            cited_numbers = sorted({
                match.group(1).lower()
                for match in self.SECTION_REFERENCE_RE.finditer(text)
            })
            cited_ids = [
                f"{document_id}:section:{number}"
                for number in cited_numbers
                if number != section["number"].lower()
            ]
            pages = [page for _, page in segment_lines]
            retrieval_text = " > ".join(
                part for part in (
                    "Residence Act (AufenthG)",
                    section.get("chapter_title", ""),
                    f"Section {section['number']}: {section['title']}",
                    f"Subsection ({subsection})" if subsection else "",
                    text,
                ) if part
            )
            records.append({
                "chunk_id": chunk_id,
                "section_id": section_id,
                "document_id": document_id,
                "section_number": section["number"],
                "section_title": section["title"],
                "subsection_number": subsection,
                "sequence_index": 0,  # assigned after all sections have been parsed
                "text": text,
                "retrieval_text": retrieval_text,
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
                "cited_section_ids": cited_ids,
            })
        return records


    def parse_act(self,path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        lines = self.read_lines(path)
        chapters: OrderedDict[str, dict[str, Any]] = OrderedDict()
        sections: list[dict[str, Any]] = []
        current_chapter: dict[str, str] = {"number": "", "title": ""}
        current_section: dict[str, Any] | None = None

        def flush_section() -> None:
            nonlocal current_section
            if current_section is not None:
                sections.append(current_section)
                current_section = None

        i = 0
        while i < len(lines):
            line, page = lines[i]
            chapter_match = self.CHAPTER_RE.match(line)
            section_match = self.SECTION_RE.match(line)
            annex_match = self.ANNEX_RE.match(line)

            if chapter_match:
                flush_section()
                if not chapters and i > 0:
                    # Keep the title, version information, and footnotes before
                    # Chapter 1 searchable as a front-matter provision.
                    front_chapter_id = f"{self.DOCUMENT_ID}:chapter:0"
                    chapters[front_chapter_id] = {
                        "chapter_id": front_chapter_id,
                        "document_id": self.DOCUMENT_ID,
                        "number": "0",
                        "title": "Front matter",
                    }
                    sections.append({
                        "number": "preamble",
                        "title": "Title and introductory notes",
                        "chapter_number": "0",
                        "chapter_title": "Front matter",
                        "body_lines": lines[:i],
                        "page_start": 1,
                    })
                title, next_i = self.following_title(lines, i + 1)
                current_chapter = {"number": chapter_match.group(1), "title": title}
                chapter_id = f"{self.DOCUMENT_ID}:chapter:{current_chapter['number']}"
                chapters[chapter_id] = {
                    "chapter_id": chapter_id,
                    "document_id": self.DOCUMENT_ID,
                    "number": current_chapter["number"],
                    "title": title,
                }
                i = next_i
                continue

            if annex_match:
                flush_section()
                title, next_i = self.following_title(lines, i + 1)
                current_chapter = {"number": "annex", "title": "Annex"}
                chapter_id = f"{self.DOCUMENT_ID}:chapter:annex"
                chapters[chapter_id] = {
                    "chapter_id": chapter_id,
                    "document_id": self.DOCUMENT_ID,
                    "number": "annex",
                    "title": "Annex",
                }
                current_section = {
                    "number": "annex",
                    "title": f"Annex: {title}" if title else "Annex",
                    "chapter_number": "annex",
                    "chapter_title": "Annex",
                    "body_lines": [],
                    "page_start": page,
                }
                i = next_i
                continue

            if section_match:
                flush_section()
                title, next_i = self.following_title(lines, i + 1)
                current_section = {
                    "number": section_match.group(1).lower(),
                    "title": title,
                    "chapter_number": current_chapter["number"],
                    "chapter_title": current_chapter["title"],
                    "body_lines": [],
                    "page_start": page,
                }
                i = next_i
                continue

            if current_section is not None:
                current_section["body_lines"].append((line, page))
            i += 1

        flush_section()

        document_text = path.read_text(encoding="utf-8-sig", errors="replace")
        version_match = re.search(r"Act of\s+(\d{1,2} [A-Za-z]+ \d{4})", document_text)
        document = {
            "document_id": self.DOCUMENT_ID,
            "title": "Act on the Residence, Economic Activity and Integration of Foreigners in the Federal Territory",
            "short_title": "Residence Act",
            "abbreviation": "AufenthG",
            "language": "English",
            "version_note": "English translation includes amendments through 8 May 2024",
            "version_date": version_match.group(1) if version_match else "8 May 2024",
            "source_file": str(path.resolve()),
            "source_sha256": hashlib.sha256(document_text.encode("utf-8")).hexdigest(),
        }

        provision_rows: list[dict[str, Any]] = []
        section_rows: list[dict[str, Any]] = []
        for section in sections:
            section["section_id"] = f"{self.DOCUMENT_ID}:section:{section['number']}"
            section["document_id"] = self.DOCUMENT_ID
            section["chapter_id"] = f"{self.DOCUMENT_ID}:chapter:{section['chapter_number']}"
            section_rows.append({
                "section_id": section["section_id"],
                "document_id": self.DOCUMENT_ID,
                "chapter_id": section["chapter_id"],
                "number": section["number"],
                "title": section["title"],
                "chapter_number": section["chapter_number"],
                "page_start": section["page_start"],
            })
            provision_rows.extend(self.provision_records(section, self.DOCUMENT_ID))

        # Keep stable order for NEXT_PROVISION edges and retrieval metadata.
        for sequence_index, record in enumerate(provision_rows):
            record["sequence_index"] = sequence_index

        return document, list(chapters.values()), section_rows, provision_rows





    def write_rows(self,session: Any, query: str, rows: list[dict[str, Any]], batch_size: int = 500) -> None:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            session.execute_write(lambda tx, q, data: tx.run(q, rows=data).consume(), query, batch)


    def import_graph(self,uri: str, username: str, password: str, database: str, parsed: tuple[Any, ...]) -> None:
        document, chapters, sections, provisions = parsed
        driver = GraphDatabase.driver(uri, auth=(username, password))
        try:
            driver.verify_connectivity()
            with driver.session(database=database) as session:
                for constraint in self.graph_schema.CONSTRAINTS:
                    session.run(constraint).consume()
                session.execute_write(lambda tx: tx.run(self.graph_schema.UPSERT_DOCUMENT, document=document).consume())
                self.write_rows(session, self.graph_schema.UPSERT_CHAPTERS, chapters)
                self.write_rows(session, self.graph_schema.UPSERT_SECTIONS, sections)
                self.write_rows(session, self.graph_schema.UPSERT_PROVISIONS, provisions)

                next_rows = [
                    {"from_id": provisions[i]["chunk_id"], "to_id": provisions[i + 1]["chunk_id"]}
                    for i in range(len(provisions) - 1)
                ]
                self.write_rows(session, self.graph_schema.UPSERT_NEXT, next_rows)
                citation_rows = [
                    {"chunk_id": item["chunk_id"], "cited_section_ids": item["cited_section_ids"]}
                    for item in provisions if item["cited_section_ids"]
                ]
                self.write_rows(session, self.graph_schema.UPSERT_CITATIONS, citation_rows)
        finally:
            driver.close()


    def main(self) -> int:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", type=Path, default=self.DEFAULT_INPUT, help=f"Act text file (default: {self.DEFAULT_INPUT})")
        args = parser.parse_args()
        input_path = args.input.expanduser().resolve()
        if not input_path.is_file():
            parser.error(f"Input text file not found: {input_path}")

        uri = self.databse_info.NEO4J_URI
        username = self.databse_info.NEO4J_USERNAME
        password = self.databse_info.NEO4J_PASSWORD
        database = self.databse_info.NEO4J_DATABASE
        if not password:
            parser.error("Set NEO4J_PASSWORD in your environment before running this script.")

        parsed = self.parse_act(input_path)
        document, chapters, sections, provisions = parsed
        if not sections or not provisions:
            parser.error("No Chapter/Section structure was detected. Check the input text format.")

        print(f"Parsed {len(chapters)} chapters, {len(sections)} sections, and {len(provisions)} provision chunks.")
        print(f"Connecting to {uri}, database '{database}'...")
        try:
            self.import_graph(uri, username, password, database, parsed)
        except Exception as exc:
            print(f"Neo4j import failed: {exc}", file=sys.stderr)
            return 1

        print("Import complete.")
        print(f"Document: {document['short_title']} ({document['abbreviation']}, {document['version_date']})")
        print("Nodes: LegalDocument, Chapter, Section, Provision/Chunk")
        print("Relationships: HAS_CHAPTER, HAS_SECTION, HAS_PROVISION, HAS_CHUNK, NEXT_PROVISION, CITES_SECTION")
        return 0


if __name__ == "__main__":
    app = GraphBuilder()
    raise SystemExit(app.main())
