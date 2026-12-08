"""Deterministic engineering verification layer: checks citations and exact numbers against source data."""

from __future__ import annotations

import re
from typing import Any

from .schemas import ContextMemoryRef, SelectedPageRef, VerificationReport


# Matches citations like [Spec.pdf, S. 4], [S. 4], [Seite 4], (S. 3–5)
_CITATION_RE = re.compile(
    r"(?:\[[^\]]*?S(?:eite)?\.?\s*(\d+)[^\]]*\]|\bS(?:eite)?\.?\s*(\d+)\b)",
    flags=re.IGNORECASE,
)

# Matches numbers with decimals/units/percentages (excluding single tiny list indices 1. 2. 3.)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(\d{1,3}(?:[.\s]\d{3})+|\d+(?:[.,]\d+)?)\s*(%|°C|kW|MW|V|A|kWh|Ah|Hz|ms|s|bar|€|EUR|USD|MB|GB|TB|mm|cm|m|kg|nm|ppm|Tage|Monate|Jahre|Stunden)?(?![A-Za-z0-9_])"
)


# Strip markdown headings (e.g. "### 1.1", "## 2.3") and leading numbered list items ("1. ", "2.1 ")
_MD_HEADING_NUM_RE = re.compile(r"(?m)^(#{1,6}\s+)\d+(?:\.\d+)*\.?\s*")
_MD_LIST_NUM_RE = re.compile(r"(?m)^(\s*)\d+(?:\.\d+)*[.)]\s+")


def _strip_structural_numbering(text: str) -> str:
    cleaned = _MD_HEADING_NUM_RE.sub(r"\1", text)
    cleaned = _MD_LIST_NUM_RE.sub(r"\1", cleaned)
    return cleaned


def _normalize_num(val: str) -> set[str]:
    """Generate common German/English formatted variants of a number for fair matching."""
    raw = val.strip()
    variants = {raw}
    # 1.200 -> 1200, 1200 -> 1.200 / 1,200
    no_sep = re.sub(r"(?<=\d)[.\s](?=\d{3}\b)", "", raw)
    variants.add(no_sep)
    if "," in no_sep:
        variants.add(no_sep.replace(",", "."))
    if "." in no_sep:
        variants.add(no_sep.replace(".", ","))
    return {v.strip() for v in variants if v.strip()}


def verify_answer(
    answer: str,
    selected_pages: list[SelectedPageRef],
    page_rows: list[dict[str, Any]],
    *,
    context_memories: list[ContextMemoryRef] | None = None,
    memory_texts: list[str] | None = None,
) -> VerificationReport:
    """
    Deterministically audit model output against loaded page evidence + Qdrant hierarchical context blocks:
    1. Every cited page number must exist in selected_pages OR covered Qdrant context block ranges.
    2. Key numerical values (with units or >= 2 digits) are checked against
       loaded native PDF text + structured visual extractions + loaded block/doc summaries.
    """
    loaded_page_nums = {p.page_number for p in selected_pages}
    for mem in context_memories or []:
        for pnum in range(mem.page_start, mem.page_end + 1):
            loaded_page_nums.add(pnum)
    cited_raw: list[int] = []
    for m in _CITATION_RE.finditer(answer):
        num = int(m.group(1) or m.group(2))
        if num not in cited_raw:
            cited_raw.append(num)

    valid_cites = [f"S. {n}" for n in cited_raw if n in loaded_page_nums]
    invalid_cites = [f"S. {n}" for n in cited_raw if n not in loaded_page_nums]

    # Build combined ground-truth corpus from loaded pages + hierarchical Qdrant blocks
    evidence_corpus = "\n".join(
        [f"{r.get('native_text', '')}\n{r.get('searchable_text', '')}" for r in page_rows]
        + list(memory_texts or [])
    )
    evidence_compact = evidence_corpus.replace(" ", "")

    checked_nums: list[str] = []
    verified_nums: list[str] = []
    unverified_nums: list[str] = []
    seen_labels: set[str] = set()

    answer_for_nums = _strip_structural_numbering(answer)
    for m in _NUMBER_RE.finditer(answer_for_nums):
        num_str = m.group(1).strip()
        unit_str = (m.group(2) or "").strip()
        # Skip trivial single-digit list numbers / page references without units
        if not unit_str and len(re.sub(r"\D", "", num_str)) < 2:
            continue
        # Skip numbers that are simply cited page numbers (1- to 4-digit PDF pages)
        if not unit_str and num_str.isdigit() and int(num_str) in loaded_page_nums and len(num_str) <= 4:
            continue

        label = f"{num_str} {unit_str}".strip() if unit_str else num_str
        if label in seen_labels:
            continue
        seen_labels.add(label)
        checked_nums.append(label)

        variants = _normalize_num(num_str)
        found = any(
            (v in evidence_corpus or v.replace(" ", "") in evidence_compact)
            for v in variants
        )
        if found:
            verified_nums.append(label)
        else:
            unverified_nums.append(label)

    notes: list[str] = []
    if not cited_raw and selected_pages:
        notes.append("Keine expliziten Seitenzahlen ('S. X') in der Antwort zitiert.")
    if invalid_cites:
        notes.append(f"Zitierte Seiten waren nicht im geladenen Kontext: {', '.join(invalid_cites)}")
    if unverified_nums:
        notes.append(
            "Folgende Zahlen standen nicht wortwoertlich im Text-/Extraktionsindex "
            "(koennen aus visueller Berechnung/Diagramm-Interpolation stammen): "
            + ", ".join(unverified_nums[:8])
        )

    passed = len(invalid_cites) == 0 and (len(valid_cites) > 0 or not selected_pages)
    return VerificationReport(
        cited_pages=[f"S. {n}" for n in cited_raw],
        valid_citations=valid_cites,
        invalid_citations=invalid_cites,
        checked_numbers=checked_nums,
        verified_numbers=verified_nums,
        unverified_numbers=unverified_nums,
        passed=passed,
        notes=notes,
    )
