#!/usr/bin/env python3
"""Explore a folder of text documents and write simple corpus statistics.

Supported input files: .txt, .md, and .rst (UTF-8, with fallback decoding).
Documents directly inside a subfolder are assigned that subfolder as their
group. A four-digit year in the filename (e.g. report_2024.txt) is used for
the optional yearly trend analysis.

Example:
    python document_corpus_analysis.py ./my_documents --output ./analysis

Optional named-entity extraction requires spaCy and a language model, e.g.:
    python -m pip install spacy
    python -m spacy download en_core_web_sm
    python document_corpus_analysis.py ./my_documents --spacy-model en_core_web_sm
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst"}

# A small English stopword list keeps the script dependency-free. Add words
# relevant to your corpus with --extra-stopwords-file, one word per line.
DEFAULT_STOPWORDS = set("""a an and are as at be been being by for from had has have he her hers him his i in is it its me my of on or our ours she that the their theirs them they this to was we were what when where which who will with you your yours not but if into over under than then also can could may might should would""".split())

WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
YEAR_RE = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")


@dataclass
class Document:
    path: Path
    group: str
    year: Optional[int]
    text: str
    tokens: list[str]


def read_text(path: Path) -> str:
    """Read a text file, replacing malformed byte sequences if necessary."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="replace")


def get_group(path: Path, root: Path) -> str:
    relative = path.relative_to(root)
    return relative.parts[0] if len(relative.parts) > 1 else "all"


def get_year(path: Path) -> Optional[int]:
    match = YEAR_RE.search(path.stem)
    return int(match.group(1)) if match else None


def tokenize(text: str, stopwords: set[str], min_length: int) -> list[str]:
    tokens = [m.group(0).lower().replace("’", "'") for m in WORD_RE.finditer(text)]
    return [token for token in tokens if len(token) >= min_length and token not in stopwords]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Folder containing .txt, .md, or .rst files")
    parser.add_argument("--output", type=Path, default=Path("corpus_analysis"), help="Output folder (default: ./corpus_analysis)")
    parser.add_argument("--top-n", type=int, default=100, help="Number of top words/phrases to retain (default: 100)")
    parser.add_argument("--min-word-length", type=int, default=2, help="Ignore shorter tokens (default: 2)")
    parser.add_argument("--include-stopwords", action="store_true", help="Include common words such as 'the' and 'and'")
    parser.add_argument("--extra-stopwords-file", type=Path, help="Optional UTF-8 file with one additional stopword per line")
    parser.add_argument("--spacy-model", help="Optional installed spaCy model for named-entity extraction")
    args = parser.parse_args()

    root = args.input.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Input folder does not exist or is not a folder: {root}")
    if args.top_n < 1 or args.min_word_length < 1:
        parser.error("--top-n and --min-word-length must be positive")

    stopwords = set() if args.include_stopwords else set(DEFAULT_STOPWORDS)
    if args.extra_stopwords_file:
        stopwords.update(line.strip().lower() for line in args.extra_stopwords_file.read_text(encoding="utf-8").splitlines() if line.strip())

    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not paths:
        parser.error(f"No supported text files found under {root}")

    documents: list[Document] = []
    for path in paths:
        text = read_text(path)
        documents.append(Document(path, get_group(path, root), get_year(path), text,
                                  tokenize(text, stopwords, args.min_word_length)))

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Document-level measurements and group/year distributions.
    doc_rows = []
    group_docs: Counter[str] = Counter()
    group_words: Counter[tuple[str, str]] = Counter()
    group_doc_freq: Counter[tuple[str, str]] = Counter()
    overall_words: Counter[str] = Counter()
    overall_doc_freq: Counter[str] = Counter()
    phrase_counts: Counter[tuple[str, str]] = Counter()
    phrase_doc_freq: Counter[tuple[str, str]] = Counter()
    yearly_doc_freq: Counter[tuple[int, str]] = Counter()
    yearly_docs: Counter[int] = Counter()

    for doc in documents:
        unique_tokens = set(doc.tokens)
        group_docs[doc.group] += 1
        overall_words.update(doc.tokens)
        overall_doc_freq.update(unique_tokens)
        group_words.update({(doc.group, token): count for token, count in Counter(doc.tokens).items()})
        group_doc_freq.update((doc.group, token) for token in unique_tokens)

        bigrams = list(zip(doc.tokens, doc.tokens[1:]))
        bigram_counts = Counter(bigrams)
        phrase_counts.update({(doc.group, " ".join(pair)): count for pair, count in bigram_counts.items()})
        phrase_doc_freq.update((doc.group, " ".join(pair)) for pair in set(bigrams))

        if doc.year is not None:
            yearly_docs[doc.year] += 1
            yearly_doc_freq.update((doc.year, token) for token in unique_tokens)

        doc_rows.append({
            "file": str(doc.path.relative_to(root)),
            "group": doc.group,
            "year_from_filename": doc.year if doc.year is not None else "",
            "raw_word_count": len(WORD_RE.findall(doc.text)),
            "analyzed_token_count": len(doc.tokens),
            "unique_analyzed_tokens": len(unique_tokens),
        })

    write_csv(output / "document_stats.csv",
              ["file", "group", "year_from_filename", "raw_word_count", "analyzed_token_count", "unique_analyzed_tokens"], doc_rows)

    all_word_rows = [{"word": word, "count": count, "documents_containing_word": overall_doc_freq[word]}
                     for word, count in overall_words.most_common()]
    write_csv(output / "all_unique_words.csv", ["word", "count", "documents_containing_word"], all_word_rows)
    top_word_rows = all_word_rows[:args.top_n]
    write_csv(output / "word_frequency.csv", ["word", "count", "documents_containing_word"], top_word_rows)

    group_word_rows = [{"group": group, "word": word, "count": count,
                        "documents_containing_word": group_doc_freq[(group, word)]}
                       for (group, word), count in sorted(group_words.items(), key=lambda item: (item[0][0], -item[1], item[0][1]))]
    write_csv(output / "group_word_frequency.csv", ["group", "word", "count", "documents_containing_word"], group_word_rows)

    group_rows = []
    for group, count in sorted(group_docs.items()):
        group_raw_words = sum(int(row["raw_word_count"]) for row in doc_rows if row["group"] == group)
        group_rows.append({"group": group, "documents": count, "raw_words": group_raw_words,
                           "mean_raw_words_per_document": round(group_raw_words / count, 2)})
    write_csv(output / "group_distribution.csv", ["group", "documents", "raw_words", "mean_raw_words_per_document"], group_rows)

    phrase_rows = [{"group": group, "phrase": phrase, "count": count,
                    "documents_containing_phrase": phrase_doc_freq[(group, phrase)]}
                   for (group, phrase), count in sorted(phrase_counts.items(), key=lambda item: (item[0][0], -item[1], item[0][1]))]
    write_csv(output / "frequent_bigrams.csv", ["group", "phrase", "count", "documents_containing_phrase"], phrase_rows)

    trend_rows = [{"year": year, "word": word, "documents_containing_word": count,
                   "documents_in_year": yearly_docs[year],
                   "document_percentage": round(100 * count / yearly_docs[year], 2)}
                  for (year, word), count in sorted(yearly_doc_freq.items(), key=lambda item: (item[0][0], -item[1], item[0][1]))]
    write_csv(output / "yearly_word_trends.csv",
              ["year", "word", "documents_containing_word", "documents_in_year", "document_percentage"], trend_rows)

    if args.spacy_model:
        try:
            import spacy
            nlp = spacy.load(args.spacy_model)
        except (ImportError, OSError) as exc:
            parser.error(f"Could not load spaCy model '{args.spacy_model}': {exc}")
        entity_counts: Counter[tuple[str, str]] = Counter()
        entity_doc_freq: Counter[tuple[str, str]] = Counter()
        for doc in documents:
            entities = [(ent.text.strip(), ent.label_) for ent in nlp(doc.text).ents if ent.text.strip()]
            found = set(entities)
            entity_doc_freq.update(found)
            entity_counts.update(entities)
        entity_rows = [{"entity": entity, "label": label, "mentions": count,
                        "documents_containing_entity": entity_doc_freq[(entity, label)]}
                       for (entity, label), count in entity_counts.most_common()]
        write_csv(output / "named_entities.csv", ["entity", "label", "mentions", "documents_containing_entity"], entity_rows)

    summary = [
        f"Documents analyzed: {len(documents)}",
        f"Groups (top-level subfolders): {len(group_docs)}",
        f"Unique analyzed words: {len(overall_words)}",
        f"Documents with a year in the filename: {sum(yearly_docs.values())}",
        f"Output folder: {output}",
        "",
        "Notes:",
        "- Word counts exclude the built-in English stopword list and any added stopwords.",
        "- Groups come from each file's first-level subfolder; files in the input root are grouped as 'all'.",
        "- Yearly trends use a four-digit year found in the filename, not file modification time.",
        "- Bigrams are adjacent word pairs after stopword removal; review them for context.",
    ]
    (output / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("Analysis complete.")
    print(f"Documents: {len(documents)} | groups: {len(group_docs)} | unique analyzed words: {len(overall_words)}")
    print(f"Results saved in: {output}")


if __name__ == "__main__":
    main()
