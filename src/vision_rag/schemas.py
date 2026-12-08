"""Strict Pydantic schemas ensuring zero-omission extraction, 3-level hierarchical memory, and full telemetry."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ExtractedTable(BaseModel):
    title: str = Field(default="", description="Table caption or heading if present")
    headers: list[str] = Field(default_factory=list, description="Exact column headers")
    rows: list[list[str]] = Field(
        default_factory=list,
        description="ALL rows of the table verbatim without omitting any row or cell",
    )
    notes: str = Field(default="", description="Footnotes, legends, or color rules attached to this table")


class VisualElement(BaseModel):
    element_type: Literal[
        "chart",
        "diagram",
        "schematic",
        "table_visual",
        "badge",
        "stamp",
        "formula",
        "photo",
        "warning_box",
        "other",
    ] = Field(default="other")
    title: str = Field(default="")
    description: str = Field(default="", description="Precise description of visual structure and trends")
    axes_or_legend: str = Field(default="", description="Axis names, units, scales, and legend entries")
    extracted_values: list[str] = Field(
        default_factory=list,
        description="Every readable data point, threshold, curve value, peak, or label from the visual",
    )
    color_semantics: str = Field(
        default="",
        description="Meaning conveyed by color coding (e.g. green=pass, yellow=conditional, red=fail)",
    )


class MetricItem(BaseModel):
    label: str = Field(default="")
    value: str = Field(default="")
    unit: str = Field(default="")
    context: str = Field(default="")


class CrossReference(BaseModel):
    raw_text: str = Field(default="", description="Exact cross-reference phrase e.g. 'siehe Seite 6'")
    target_page: int | None = Field(default=None, description="Referenced page number if explicitly stated")
    target_section: str = Field(default="", description="Referenced chapter, table, figure, or appendix")


class PageExtraction(BaseModel):
    """Exhaustive structured representation of a single PDF page image (Level 1)."""

    page_title: str = Field(default="", description="Main heading or page title")
    section_hierarchy: list[str] = Field(default_factory=list, description="All headings/subheadings on this page")
    document_type: str = Field(default="", description="e.g. specification, test_report, chart, contract, bom")
    full_summary: str = Field(default="", description="Comprehensive, lossless summary capturing all key content")
    verbatim_key_facts: list[str] = Field(
        default_factory=list,
        description="All critical facts, clauses, thresholds, and conclusions from the page",
    )
    entities: list[str] = Field(
        default_factory=list,
        description="Products, standards (ISO/DIN/IEC), organizations, IDs, dates, people",
    )
    tables: list[ExtractedTable] = Field(default_factory=list)
    visual_elements: list[VisualElement] = Field(default_factory=list)
    exact_numbers_and_metrics: list[MetricItem] = Field(default_factory=list)
    footnotes_and_warnings: list[str] = Field(
        default_factory=list,
        description="ALL footnotes, small print, derating rules, disclaimers, and safety warnings",
    )
    cross_references: list[CrossReference] = Field(
        default_factory=list,
        description="References to other pages, sections, tables, figures, or appendices",
    )
    keywords: list[str] = Field(default_factory=list, description="German and English retrieval keywords")
    visual_density: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Use 'high' for dense tables, small print, charts, or technical schematics",
    )
    has_unreadable_regions: bool = Field(
        default=False,
        description="True if any region was blurry or too small to read reliably at standard resolution",
    )

    def to_searchable_text(self, native_text: str = "") -> str:
        """Flatten every extracted datum + native text into a lossless searchable string."""
        parts: list[str] = []
        if self.page_title:
            parts.append(f"TITEL: {self.page_title}")
        if self.section_hierarchy:
            parts.append("ABSCHNITTE: " + " | ".join(self.section_hierarchy))
        if self.document_type:
            parts.append(f"TYP: {self.document_type}")
        if self.full_summary:
            parts.append(f"ZUSAMMENFASSUNG: {self.full_summary}")
        if self.verbatim_key_facts:
            parts.append("FAKTEN:\n" + "\n".join(f"- {f}" for f in self.verbatim_key_facts))
        if self.entities:
            parts.append("ENTITAETEN: " + ", ".join(self.entities))
        for tbl in self.tables:
            hdr = " | ".join(tbl.headers)
            rows_txt = "\n".join(" | ".join(r) for r in tbl.rows)
            parts.append(f"TABELLE ({tbl.title}):\n{hdr}\n{rows_txt}\n{tbl.notes}")
        for vis in self.visual_elements:
            vals = "; ".join(vis.extracted_values)
            parts.append(
                f"VISUELL [{vis.element_type}] ({vis.title}): {vis.description} | "
                f"ACHSEN/LEGENDE: {vis.axes_or_legend} | WERTE: {vals} | FARBEN: {vis.color_semantics}"
            )
        if self.exact_numbers_and_metrics:
            m_txt = "; ".join(
                f"{m.label}: {m.value} {m.unit} ({m.context})".strip()
                for m in self.exact_numbers_and_metrics
            )
            parts.append(f"KENNZAHLEN: {m_txt}")
        if self.footnotes_and_warnings:
            parts.append("FUSSNOTEN/WARNUNGEN:\n" + "\n".join(f"- {w}" for w in self.footnotes_and_warnings))
        if self.cross_references:
            xr = "; ".join(
                f"{c.raw_text} (S.{c.target_page or '?'}, {c.target_section})" for c in self.cross_references
            )
            parts.append(f"QUERVERWEISE: {xr}")
        if self.keywords:
            parts.append("KEYWORDS: " + ", ".join(self.keywords))
        if native_text.strip():
            parts.append("NATIVE_PDF_TEXT:\n" + native_text.strip())
        return "\n\n".join(p for p in parts if p.strip())


class BlockSummary(BaseModel):
    """Hierarchical Level 2 memory: lossless context block summarizing X consecutive PDF pages."""

    block_title: str = Field(default="", description="Concise title describing this X-page section")
    page_start: int = Field(default=0, description="First page number covered by this block")
    page_end: int = Field(default=0, description="Last page number covered by this block")
    executive_summary: str = Field(
        default="",
        description="Cohesive narrative preserving cross-page context, logic, and dependencies",
    )
    key_findings_and_metrics: list[str] = Field(
        default_factory=list,
        description="ALL important numbers, thresholds, test results, statuses, and specs with page refs (S. X)",
    )
    visual_highlights: list[str] = Field(
        default_factory=list,
        description="Summary of every chart, diagram, color-coded matrix, or stamp in this block with S. X",
    )
    open_risks_and_constraints: list[str] = Field(
        default_factory=list,
        description="ALL exceptions, derating rules, footnotes, failed/yellow checks, and compliance constraints",
    )
    cross_references: list[str] = Field(
        default_factory=list,
        description="References pointing to pages outside this block",
    )
    keywords: list[str] = Field(default_factory=list)

    def to_searchable_text(self) -> str:
        parts = [f"KONTEXTBLOCK S. {self.page_start}-{self.page_end}: {self.block_title}"]
        if self.executive_summary:
            parts.append(f"UEBERBLICK: {self.executive_summary}")
        if self.key_findings_and_metrics:
            parts.append("KERNFAKTEN & WERTE:\n" + "\n".join(f"- {x}" for x in self.key_findings_and_metrics))
        if self.visual_highlights:
            parts.append("VISUELLE ELEMENTE:\n" + "\n".join(f"- {x}" for x in self.visual_highlights))
        if self.open_risks_and_constraints:
            parts.append("RISIKEN, AUFLAGEN & AUSNAHMEN:\n" + "\n".join(f"- {x}" for x in self.open_risks_and_constraints))
        if self.cross_references:
            parts.append("QUERVERWEISE: " + "; ".join(self.cross_references))
        if self.keywords:
            parts.append("KEYWORDS: " + ", ".join(self.keywords))
        return "\n\n".join(parts)


class DocumentSummary(BaseModel):
    """Hierarchical Level 3 memory: whole-document overview synthesized from all X-page blocks."""

    document_title: str = Field(default="")
    overall_summary: str = Field(default="", description="Complete executive overview of the entire PDF")
    main_sections_map: list[str] = Field(
        default_factory=list,
        description="Page-by-page or section-by-section map e.g. 'S. 1: Deckblatt', 'S. 3: Kennlinie'",
    )
    critical_findings_and_risks: list[str] = Field(
        default_factory=list,
        description="All critical risks, failed/yellow tests, approvals, footnotes, and security rules with S. X",
    )
    key_metrics_overview: list[str] = Field(
        default_factory=list,
        description="Most important exact metrics, limits, dates, and budgets across the whole PDF with S. X",
    )
    keywords: list[str] = Field(default_factory=list)

    def to_searchable_text(self) -> str:
        parts = [f"DOKUMENT-UEBERSICHT: {self.document_title}"]
        if self.overall_summary:
            parts.append(f"GESAMTZUSAMMENFASSUNG: {self.overall_summary}")
        if self.main_sections_map:
            parts.append("INHALTSKARTE:\n" + "\n".join(f"- {x}" for x in self.main_sections_map))
        if self.critical_findings_and_risks:
            parts.append("KRITISCHE RISIKEN & AUFLAGEN:\n" + "\n".join(f"- {x}" for x in self.critical_findings_and_risks))
        if self.key_metrics_overview:
            parts.append("KENNZAHLEN-UEBERBLICK:\n" + "\n".join(f"- {x}" for x in self.key_metrics_overview))
        if self.keywords:
            parts.append("KEYWORDS: " + ", ".join(self.keywords))
        return "\n\n".join(parts)


class OMLXTelemetry(BaseModel):
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    ttft_s: float = 0.0
    total_time_s: float = 0.0
    wall_time_s: float = 0.0
    prompt_tok_s: float = 0.0
    gen_tok_s: float = 0.0

    @property
    def cache_hit_ratio(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return round(self.cached_tokens / self.prompt_tokens, 4)


class SelectedPageRef(BaseModel):
    doc_id: str
    filename: str
    page_number: int
    reason: str = ""  # retrieved | window_neighbor | cross_reference | full_document
    score: float = 0.0
    resolution: Literal["std", "hires"] = "std"
    image_path: str = ""


class ContextMemoryRef(BaseModel):
    level: Literal["block", "document"]
    doc_id: str
    filename: str
    page_start: int
    page_end: int
    title: str = ""
    score: float = 0.0


class VerificationReport(BaseModel):
    cited_pages: list[str] = Field(default_factory=list)
    valid_citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    checked_numbers: list[str] = Field(default_factory=list)
    verified_numbers: list[str] = Field(default_factory=list)
    unverified_numbers: list[str] = Field(default_factory=list)
    passed: bool = True
    notes: list[str] = Field(default_factory=list)


class QueryResult(BaseModel):
    mode: Literal["hybrid_vision", "full_vision", "text_chunk_baseline"]
    question: str
    answer: str
    reasoning_content: str = ""
    selected_pages: list[SelectedPageRef] = Field(default_factory=list)
    context_memories: list[ContextMemoryRef] = Field(default_factory=list)
    telemetry: OMLXTelemetry = Field(default_factory=OMLXTelemetry)
    verification: VerificationReport = Field(default_factory=VerificationReport)
