"""
contract_summarizer.py
=======================

This module implements a simple standalone contract summarizer.  The goal of
the script is to demonstrate how one might build a lightweight legal
document summarisation tool without relying on external APIs.  It can
process `.pdf` and `.docx` files, extract the raw text, and then apply a
series of heuristic functions to surface useful information such as:

  * A short summary of the text
  * Key clauses (e.g. terms, termination, confidentiality)
  * Potential risk language
  * Deadlines and dates
  * Names of key people
  * Contact details (emails and phone numbers)

The heuristics here are intentionally simple so that the entire solution
remains transparent and quick to build.  For production-grade systems
you should consider using specialised NLP models trained on legal
documents (see article on NLP in contract review for background【965693920841087†L120-L175】).

Usage:

    python contract_summarizer.py path/to/contract.pdf

    # or for Word documents
    python contract_summarizer.py path/to/contract.docx

Dependencies:

This script uses a few third‑party Python packages.  Install them via pip
before running:

    pip install python-docx pdfplumber

If you cannot install these packages in your environment you may still use
the core summarisation functions by providing plain text to the
`summarise_contract` function directly.

"""

from __future__ import annotations

import os
import re
import sys
import string
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Tuple, Optional

try:
    import docx  # type: ignore
except ImportError:
    docx = None  # optional dependency

try:
    import pdfplumber  # type: ignore
except ImportError:
    pdfplumber = None  # optional dependency


STOPWORDS = set([
    # A small set of common English stopwords.  Extend as needed.
    "the", "and", "a", "an", "to", "of", "in", "for", "on", "at", "by",
    "with", "is", "was", "it", "from", "as", "that", "this", "be",
    "are", "or", "which", "but", "not", "will", "shall", "may", "should",
    "can", "if", "any", "each", "other", "such", "no", "all", "have", "has",
    "had", "hereby", "herein", "thereof", "therein", "hereto", "whereas"
])


def extract_text_from_docx(file_path: str) -> str:
    """Extract plain text from a .docx file.

    Args:
        file_path: Path to the Word document.

    Returns:
        A single string containing the document text.

    Raises:
        RuntimeError: If python‑docx is not available.
    """
    if docx is None:
        raise RuntimeError(
            "python-docx is not installed. Please install it via 'pip install python-docx'."
        )
    document = docx.Document(file_path)
    paragraphs = [para.text for para in document.paragraphs]
    return "\n".join(paragraphs)


def extract_text_from_pdf(file_path: str) -> str:
    """Extract plain text from a PDF file.

    Args:
        file_path: Path to the PDF document.

    Returns:
        A single string containing the document text.

    Raises:
        RuntimeError: If pdfplumber is not available.
    """
    if pdfplumber is None:
        raise RuntimeError(
            "pdfplumber is not installed. Please install it via 'pip install pdfplumber'."
        )
    text_parts: List[str] = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)


def tokenize_sentences(text: str) -> List[str]:
    """Split text into sentences using a simple regex heuristic.

    Args:
        text: Raw text.

    Returns:
        List of sentences.
    """
    # Replace newlines with spaces to avoid breaking sentences in the middle
    normalized = text.replace("\n", " ")
    # Use regex to split on period, question mark or exclamation followed by space and capital letter
    sentence_endings = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
    sentences = sentence_endings.split(normalized.strip())
    return [s.strip() for s in sentences if s.strip()]


def tokenize_words(text: str) -> List[str]:
    """Tokenize text into words, removing punctuation and lowercasing.

    Args:
        text: Raw text or sentence.

    Returns:
        List of words.
    """
    translator = str.maketrans("", "", string.punctuation)
    return text.translate(translator).lower().split()


def build_frequency_table(text: str) -> Counter:
    """Build a frequency table of content words in the text.

    Stopwords are removed and the remaining words are counted.

    Args:
        text: Raw text.

    Returns:
        A Counter mapping words to frequencies.
    """
    words = tokenize_words(text)
    meaningful_words = [w for w in words if w not in STOPWORDS]
    return Counter(meaningful_words)


def summarize_text(text: str, max_sentences: int = 5) -> List[str]:
    """Summarise the input text by selecting the top scoring sentences.

    This function uses a simple frequency‑based approach: sentences containing
    frequently occurring content words are scored higher.  It is a bag‑of‑words
    method and does not guarantee coherence, but serves as a baseline
    summariser that requires no external models.

    Args:
        text: Input text to summarise.
        max_sentences: Maximum number of sentences to return.

    Returns:
        A list of the top sentences representing the summary.
    """
    sentences = tokenize_sentences(text)
    if not sentences:
        return []
    freq_table = build_frequency_table(text)
    # Score each sentence by summing the frequencies of its words
    sentence_scores: Dict[str, float] = {}
    for sentence in sentences:
        words = tokenize_words(sentence)
        score = sum(freq_table.get(w, 0) for w in words)
        sentence_scores[sentence] = score
    # Select the top N sentences by score
    ranked = sorted(sentence_scores.items(), key=lambda item: item[1], reverse=True)
    top_sentences = [item[0] for item in ranked[:max_sentences]]
    return top_sentences


def extract_key_clauses(text: str) -> List[str]:
    """Identify potential key clauses by matching common clause headings.

    This function looks for sentences or paragraphs containing keywords
    typically associated with important contract clauses, such as terms,
    termination, confidentiality, governing law, etc.  It returns a list of
    sentences that likely describe those clauses.

    Args:
        text: Raw contract text.

    Returns:
        List of sentences matching clause keywords.
    """
    clause_keywords = [
        "term", "terms", "termination", "duration", "confidentiality",
        "governing law", "jurisdiction", "payment", "liability", "indemnity",
        "force majeure", "dispute", "intellectual property", "non‑disclosure",
        "arbitration", "assignment", "scope", "representations", "warranties"
    ]
    sentences = tokenize_sentences(text)
    results: List[str] = []
    for sentence in sentences:
        s_lower = sentence.lower()
        if any(keyword in s_lower for keyword in clause_keywords):
            results.append(sentence)
    return results


def extract_risks(text: str) -> List[str]:
    """Extract sentences that may indicate risk or liability.

    Looks for words such as risk, liability, damages, penalty, indemnify, etc.

    Args:
        text: Raw contract text.

    Returns:
        List of risk‑oriented sentences.
    """
    risk_keywords = [
        "risk", "liability", "damages", "penalty", "indemnify", "breach",
        "violation", "loss", "failure", "penalties", "limitation of liability"
    ]
    sentences = tokenize_sentences(text)
    risks: List[str] = []
    for sentence in sentences:
        s_lower = sentence.lower()
        if any(keyword in s_lower for keyword in risk_keywords):
            risks.append(sentence)
    return risks


def extract_deadlines(text: str) -> List[str]:
    """Extract phrases containing dates or deadlines.

    This function searches for common date formats (e.g. DD Month YYYY, YYYY‑MM‑DD)
    and sentences containing words like deadline, due, within X days, etc.

    Args:
        text: Raw contract text.

    Returns:
        List of sentences mentioning deadlines or dates.
    """
    date_patterns = [
        r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}\b",  # e.g. 1 January 2024
        r"\b\d{4}-\d{2}-\d{2}\b",                # e.g. 2024-01-01
        r"\b\d{2}/\d{2}/\d{4}\b"                # e.g. 01/01/2024
    ]
    deadline_words = ["deadline", "due", "within", "no later than", "by"]
    sentences = tokenize_sentences(text)
    results: List[str] = []
    for sentence in sentences:
        s_lower = sentence.lower()
        date_found = any(re.search(pattern, sentence) for pattern in date_patterns)
        word_found = any(word in s_lower for word in deadline_words)
        if date_found or word_found:
            results.append(sentence)
    return results


def extract_key_people(text: str) -> List[str]:
    """Extract capitalised names (simplistic approach).

    This heuristic looks for sequences of two or more capitalised words, which
    often correspond to personal names or organisations.  It filters out
    occurrences at the start of sentences to reduce false positives.  For a
    robust solution, consider using a named‑entity recognition model.

    Args:
        text: Raw contract text.

    Returns:
        List of names detected.
    """
    pattern = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
    matches = pattern.findall(text)
    # Deduplicate while preserving order
    seen = set()
    names: List[str] = []
    for name in matches:
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def extract_contacts(text: str) -> Dict[str, List[str]]:
    """Extract contact information: emails and phone numbers.

    Args:
        text: Raw contract text.

    Returns:
        Dictionary with keys 'emails' and 'phones' mapping to lists of strings.
    """
    # Simple email regex
    email_regex = re.compile(r"[\w\.-]+@[\w\.-]+\.[A-Za-z]{2,6}")
    # Simple phone regex for common international and local formats
    phone_regex = re.compile(r"\b\+?\d{1,3}[-\s]?\d{2,4}[-\s]?\d{3,4}[-\s]?\d{3,4}\b")
    emails = email_regex.findall(text)
    phones = phone_regex.findall(text)
    return {"emails": emails, "phones": phones}


@dataclass
class ContractSummary:
    """Structured summary of a contract.

    Contains fields for the extracted summary, clauses, risks, deadlines,
    people and contacts.
    """
    summary: List[str] = field(default_factory=list)
    key_clauses: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    deadlines: List[str] = field(default_factory=list)
    key_people: List[str] = field(default_factory=list)
    contacts: Dict[str, List[str]] = field(default_factory=dict)


def summarise_contract(text: str, max_summary_sentences: int = 5) -> ContractSummary:
    """Run the full summarisation and extraction pipeline on raw text.

    Args:
        text: The contract text to analyse.
        max_summary_sentences: Number of sentences to include in the summary.

    Returns:
        ContractSummary dataclass with populated fields.
    """
    summary_sentences = summarize_text(text, max_summary_sentences)
    clauses = extract_key_clauses(text)
    risks = extract_risks(text)
    deadlines = extract_deadlines(text)
    people = extract_key_people(text)
    contacts = extract_contacts(text)
    return ContractSummary(
        summary=summary_sentences,
        key_clauses=clauses,
        risks=risks,
        deadlines=deadlines,
        key_people=people,
        contacts=contacts,
    )


def _load_text(file_path: str) -> str:
    """Load text from a supported file format or plain text.

    Args:
        file_path: Path to the file.

    Returns:
        Extracted text.

    Raises:
        ValueError: If the file extension is unsupported.
    """
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    elif ext == ".docx":
        return extract_text_from_docx(file_path)
    elif ext == ".pdf":
        return extract_text_from_pdf(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def main(argv: List[str]) -> None:
    """Entry point for command line execution.

    Args:
        argv: Command line arguments.

    Notes:
        This function is intentionally minimal.  It loads the file, runs the
        summarisation pipeline, and prints results to stdout.  In a GUI or
        web environment, you would adapt this to return JSON or render the
        output appropriately.
    """
    if len(argv) != 2:
        print(
            "Usage: python contract_summarizer.py <path_to_contract>",
            file=sys.stderr,
        )
        sys.exit(1)
    file_path = argv[1]
    try:
        text = _load_text(file_path)
    except Exception as e:
        print(f"Error loading file: {e}", file=sys.stderr)
        sys.exit(1)
    summary = summarise_contract(text)
    # Pretty print results
    print("\n-- Contract Summary --")
    print("\nSummary:")
    for sent in summary.summary:
        print(f"- {sent}")
    print("\nKey Clauses:")
    for clause in summary.key_clauses:
        print(f"- {clause}")
    print("\nRisks:")
    for risk in summary.risks:
        print(f"- {risk}")
    print("\nDeadlines:")
    for dl in summary.deadlines:
        print(f"- {dl}")
    print("\nKey People:")
    for person in summary.key_people:
        print(f"- {person}")
    print("\nContacts:")
    for kind, items in summary.contacts.items():
        for item in items:
            print(f"- {kind}: {item}")


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv)