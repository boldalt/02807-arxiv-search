"""Text cleaning rules for arXiv titles and abstracts (used by scripts/clean.py)."""

import re

MIN_WORDS = 20
FORMATTING = r"\\(emph|textit|textbf|textrm|mathrm|mathbf|mathcal|cite)\b"


def clean_text(s: str) -> str:
    """Collapse whitespace and turn simple LaTeX into plain text ($\\alpha$ -> alpha)."""
    s = re.sub(FORMATTING, "", s)            # formatting commands carry no meaning
    s = re.sub(r"\\([a-zA-Z]+)", r"\1", s)   # \alpha -> alpha
    s = re.sub(r"[${}^_\\~]", " ", s)        # leftover LaTeX symbols
    return re.sub(r"\s+", " ", s).strip()


def is_withdrawn(abstract: str) -> bool:
    """Short abstracts that only say the paper was withdrawn."""
    a = abstract.lower()
    return "withdrawn" in a and len(a.split()) < 60
