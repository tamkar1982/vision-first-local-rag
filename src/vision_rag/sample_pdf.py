"""Generates a realistic, 100% synthetic 8-page German engineering PDF with charts, color badges, footnotes, and cross-refs."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .config import settings


def _make_architecture_diagram_png() -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    ax.text(5.0, 5.65, "Systemarchitektur & Netzwerk-Segmentierung — BPT-4000", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#0F172A")

    # Zones
    zones = [
        (0.3, 0.5, 2.8, 4.6, "#FEF2F2", "#DC2626", "Zone A: Air-Gapped HV\n(Prüfkammer / 1000 V DC)"),
        (3.6, 0.5, 2.8, 4.6, "#EFF6FF", "#2563EB", "Zone B: VLAN 10 — OT\n(Echtzeit-Steuerung)"),
        (6.9, 0.5, 2.8, 4.6, "#ECFDF5", "#059669", "Zone C: VLAN 20 — Local AI\n(On-Premise Auswertung)"),
    ]
    for x, y, w, h, fc, ec, title in zones:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.38, title, ha="center", va="top", fontsize=8, fontweight="bold", color=ec)

    # Components
    boxes = [
        (0.6, 3.0, 2.2, 0.9, "#FFFFFF", "#B91C1C", "HV-Batteriemodul\n(DUT, 800 V / 420 kW)"),
        (0.6, 1.4, 2.2, 0.9, "#FFFFFF", "#B91C1C", "Thermokammer & BMS\nCAN-FD + 64 NTC-Sensoren"),
        (3.9, 3.0, 2.2, 0.9, "#FFFFFF", "#1D4ED8", "SPS Safety-Controller\n(SIL-3, Not-Aus < 12 ms)"),
        (3.9, 1.4, 2.2, 0.9, "#FFFFFF", "#1D4ED8", "Datenlogger DAQ-900\n(10 kHz Rohdaten)"),
        (7.2, 3.0, 2.2, 0.9, "#FFFFFF", "#047857", "Local Inference Node\n(Qwen4-35B + Vision RAG)"),
        (7.2, 1.4, 2.2, 0.9, "#FFFFFF", "#047857", "Immutable Audit Store\n(SHA-256, 7 Jahre)"),
    ]
    for x, y, w, h, fc, ec, label in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7.5, color="#0F172A")

    # Arrows
    arrow_kw = dict(arrowstyle="->", color="#334155", lw=1.5)
    ax.annotate("", xy=(3.88, 3.45), xytext=(2.82, 3.45), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.88, 1.85), xytext=(2.82, 1.85), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.18, 1.85), xytext=(6.12, 1.85), arrowprops=dict(arrowstyle="->", color="#059669", lw=1.8))
    ax.text(6.65, 2.15, "Unidirektionale\nDatendiode", ha="center", va="center", fontsize=6.5, color="#047857", fontweight="bold")
    ax.annotate("", xy=(8.3, 2.98), xytext=(8.3, 2.32), arrowprops=arrow_kw)

    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_thermal_curve_png() -> io.BytesIO:
    temps = [0, 10, 20, 28, 35, 42, 48, 54, 58]
    power_kw = [180, 290, 390, 420, 415, 265, 190, 95, 0]

    fig, ax = plt.subplots(figsize=(7.0, 4.1), dpi=200)
    ax.plot(temps, power_kw, marker="o", linewidth=2.6, color="#0284C7", label="Zulässige Ladeleistung (kW)")
    ax.fill_between(temps, power_kw, color="#0284C7", alpha=0.12)

    # Highlight key points visibly ONLY inside the chart!
    ax.annotate("Peak: 420 kW @ 28 °C", xy=(28, 420), xytext=(14, 448),
                arrowprops=dict(arrowstyle="->", color="#0F172A"), fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.annotate("Thermisches Derating:\n265 kW @ 42 °C", xy=(42, 265), xytext=(43, 330),
                arrowprops=dict(arrowstyle="->", color="#D97706"), fontsize=8.5, fontweight="bold", color="#B45309")
    ax.annotate("Notabschaltung:\n0 kW @ 58 °C", xy=(58, 0), xytext=(44, 75),
                arrowprops=dict(arrowstyle="->", color="#DC2626"), fontsize=8.5, fontweight="bold", color="#B91C1C")

    ax.axvline(42, color="#F59E0B", linestyle="--", linewidth=1.3, alpha=0.8)
    ax.axvline(58, color="#DC2626", linestyle=":", linewidth=1.5, alpha=0.9)
    ax.set_title("Abb. 1: Ladeleistungs-Kennlinie BPT-4000 in Abhängigkeit der Zelltemperatur", fontsize=10, fontweight="bold", pad=10)
    ax.set_xlabel("Zelltemperatur (°C)", fontsize=9)
    ax.set_ylabel("Zulässige Ladeleistung (kW)", fontsize=9)
    ax.set_xlim(-2, 62)
    ax.set_ylim(-15, 490)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=8)

    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_cooling_barchart_png() -> io.BytesIO:
    profiles = ["Eco", "Standard", "Boost", "Winter-PreHeat"]
    energy_kwh = [14.2, 21.8, 34.6, 27.4]
    delta_t = [6.4, 3.8, 1.9, 4.1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.8), dpi=200)
    bar_colors = ["#10B981", "#0284C7", "#F59E0B", "#8B5CF6"]

    bars1 = ax1.bar(profiles, energy_kwh, color=bar_colors, edgecolor="#1E293B", linewidth=0.7)
    ax1.set_title("Energieverbrauch je Prüfzyklus (kWh)", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 42)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.tick_params(axis="x", labelsize=7.5, rotation=12)
    for b, v in zip(bars1, energy_kwh):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f} kWh", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    bars2 = ax2.bar(profiles, delta_t, color=bar_colors, edgecolor="#1E293B", linewidth=0.7)
    ax2.set_title("Max. Temperaturspreizung ΔT (Kelvin)", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, 8.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.tick_params(axis="x", labelsize=7.5, rotation=12)
    for b, v in zip(bars2, delta_t):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.1f} K", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fig.suptitle("Abb. 2: Kühlsystem-Vergleich der vier BPT-4000 Betriebsprofile", fontsize=10, fontweight="bold")
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_color_status_matrix_png() -> io.BytesIO:
    """
    Renders a color-coded test matrix where status is conveyed ONLY by visual traffic-light badges
    (Green = Bestanden, Yellow = Bedingt / Nachprüfung, Red = Nicht bestanden) — zero text status word!
    """
    rows = [
        ("T-01", "Isolationsprüfung 1.000 V DC (60 s)", "green", "Messwert: 1,42 GΩ"),
        ("T-02", "Not-Aus-Abschaltzeit SIL-3 Kette", "green", "Messwert: 9,4 ms (Grenze < 12 ms)"),
        ("T-03", "Dauerlast 400 kW bei 39 °C Umgebung", "yellow", "Derating-Regel greift (vgl. S. 4)"),
        ("T-04", "EMV-Störfestigkeit CAN-FD unter Volllast", "red", "Paketverlust 1,8 % bei 380 kW"),
        ("T-05", "Datendiode VLAN 10 → VLAN 20 Rückfluss-Test", "green", "0 Pakete Rückfluss detektiert"),
        ("T-06", "Kühlmittel-Leckagesensor Alarmkette", "yellow", "Verzögerung 2,4 s (Ziel ≤ 2,0 s)"),
    ]
    color_map = {"green": "#16A34A", "yellow": "#EAB308", "red": "#DC2626"}

    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(5.0, 7.25, "Abnahme-Prüfmatrix BPT-4000 (Visuelle Ampel-Codierung)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#0F172A")

    # Header bar
    ax.add_patch(patches.Rectangle((0.2, 6.2), 9.6, 0.65, facecolor="#0F172A"))
    ax.text(0.65, 6.52, "ID", color="white", fontsize=8.5, fontweight="bold", va="center")
    ax.text(1.5, 6.52, "Prüfpunkt", color="white", fontsize=8.5, fontweight="bold", va="center")
    ax.text(6.15, 6.52, "Status", color="white", fontsize=8.5, fontweight="bold", va="center", ha="center")
    ax.text(6.95, 6.52, "Beobachtung / Messwert", color="white", fontsize=8.5, fontweight="bold", va="center")

    for i, (tid, desc, st, note) in enumerate(rows):
        y = 5.45 - i * 0.78
        bg = "#F8FAFC" if i % 2 == 0 else "#FFFFFF"
        ax.add_patch(patches.Rectangle((0.2, y - 0.35), 9.6, 0.72, facecolor=bg, edgecolor="#E2E8F0", linewidth=0.7))
        ax.text(0.65, y, tid, fontsize=8.5, fontweight="bold", color="#0F172A", va="center")
        ax.text(1.5, y, desc, fontsize=8.0, color="#1E293B", va="center")
        # Pure color circle (no status word!)
        circle = patches.Circle((6.15, y), radius=0.19, facecolor=color_map[st], edgecolor="#0F172A", linewidth=0.8)
        ax.add_patch(circle)
        ax.text(6.95, y, note, fontsize=7.6, color="#334155", va="center")

    # Visual legend at bottom
    ax.add_patch(patches.Rectangle((0.2, 0.25), 9.6, 0.62, facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.8))
    ax.text(0.45, 0.56, "Ampel-Legende:", fontsize=8, fontweight="bold", color="#0F172A", va="center")
    for lx, col, txt in [
        (2.3, "#16A34A", "Grün = Bestanden"),
        (4.8, "#EAB308", "Gelb = Bedingt / Nachprüfung"),
        (7.7, "#DC2626", "Rot = Nicht bestanden"),
    ]:
        ax.add_patch(patches.Circle((lx, 0.56), radius=0.13, facecolor=col, edgecolor="#0F172A", linewidth=0.6))
        ax.text(lx + 0.22, 0.56, txt, fontsize=7.6, color="#0F172A", va="center")

    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_approval_stamp_png() -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(4.2, 1.5), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    rect = patches.FancyBboxPatch((0.4, 0.35), 9.2, 2.9, boxstyle="round,pad=0.1",
                                  facecolor="#FEF2F2", edgecolor="#B91C1C", linewidth=2.8, linestyle="--")
    ax.add_patch(rect)
    ax.text(5.0, 2.45, "VORAB-FREIGABE UNTER AUFLAGEN", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#B91C1C")
    ax.text(5.0, 1.55, "Auflage: Nachbesserung EMV-Schirmung (T-04) bis 15.01.2027", ha="center", va="center",
            fontsize=8.0, color="#7F1D1D", fontweight="bold")
    ax.text(5.0, 0.8, "Geprüft: Dr. M. Weber (Prüfleitung)  |  Datum: 04.12.2026", ha="center", va="center",
            fontsize=7.5, color="#991B1B")
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    return buf


def create_sample_engineering_pdf(output_path: Path | None = None) -> Path:
    """Create the synthetic 8-page German technical dossier PDF."""
    out = output_path or (settings.sample_pdfs_dir / "ApexDrive_BPT4000_Pruefbericht_2026.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="ApexDrive BPT-4000 Technisches Lastenheft & Prüfbericht",
        author="ApexDrive Engineering GmbH (Synthetisches Demo-Dokument)",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0F172A"), spaceAfter=8)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=8, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.8, leading=14, textColor=colors.HexColor("#1E293B"), spaceAfter=6)
    small_fn = ParagraphStyle("Footnote", parent=styles["Normal"], fontSize=7.2, leading=9.5, textColor=colors.HexColor("#475569"))

    story = []

    # ===== PAGE 1: Cover & Document Control =====
    story.append(Paragraph("ApexDrive Engineering GmbH — Synthetisches Demo-Dossier", small_fn))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Technisches Lastenheft & Abnahme-Prüfbericht<br/>HV-Batterieprüfstand BPT-4000", h1))
    story.append(Paragraph(
        "Dieses vollständig synthetische, datenschutzfreie Musterdokument dient als realitätsnaher "
        "Test-Korpus für Vision-First Long-Context RAG. Es kombiniert Fließtext, komplexe Tabellen, "
        "Kennlinien-Diagramme, farbcodierte Status-Matrizen, kleingedruckte Fußnoten und Querverweise.",
        body,
    ))
    story.append(Spacer(1, 8))
    meta_table = Table(
        [
            ["Dokument-ID", "AD-2026-0891", "Revision", "REV 2.4 (04.12.2026)"],
            ["Projektcode", "BPT-4000-HV", "Klassifizierung", "INTERN / ON-PREMISE ONLY"],
            ["Prüfleitung", "Dr. M. Weber", "Standort", "Prüfzentrum Berlin-Nord"],
            ["Zielnormen", "ISO 26262 (SIL-3), ISO/SAE 21434, IEC 61851", "Seitenumfang", "8 Seiten"],
        ],
        colWidths=[32 * mm, 55 * mm, 32 * mm, 55 * mm],
    )
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E2E8F0")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#E2E8F0")),
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#94A3B8")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))
    story.append(Paragraph("Revisionshistorie", h2))
    rev_table = Table(
        [
            ["Rev.", "Datum", "Änderungsbeschreibung", "Verantwortlich"],
            ["1.0", "14.08.2026", "Erstentwurf Lastenheft BPT-4000", "T. Lindner"],
            ["2.0", "22.10.2026", "Ergänzung Datendiode VLAN 10/20 & Cybersecurity (S. 6)", "K. Hoffmann"],
            ["2.4", "04.12.2026", "Abnahme-Prüfmatrix (S. 5), Kühlprofile (S. 7) & Vorab-Freigabe (S. 8)", "Dr. M. Weber"],
        ],
        colWidths=[16 * mm, 26 * mm, 100 * mm, 32 * mm],
    )
    rev_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(rev_table)
    story.append(PageBreak())

    # ===== PAGE 2: Architecture Diagram + Cross-Reference =====
    story.append(Paragraph("2. Systemarchitektur & Netzwerk-Segmentierung", h1))
    story.append(Paragraph(
        "Der HV-Batterieprüfstand BPT-4000 ist strikt in drei physikalisch und logisch getrennte "
        "Sicherheitszonen unterteilt. Rohmessdaten dürfen das lokale Prüfstandsnetzwerk unter keinen "
        "Umständen verlassen (Details zu den verbindlichen Sicherheits- und Audit-Anforderungen siehe Seite 6).",
        body,
    ))
    story.append(Spacer(1, 4))
    story.append(RLImage(_make_architecture_diagram_png(), width=172 * mm, height=100 * mm))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Wichtiger Hinweis zur Datenübertragung: Die Verbindung zwischen Zone B (OT-Steuerung) und Zone C "
        "(lokale KI-Auswertung) erfolgt ausschließlich über eine unidirektionale Hardware-Datendiode. "
        "Dadurch sind Rückwirkungen aus dem Auswertungsnetz auf die sicherheitskritische SPS ausgeschlossen.",
        body,
    ))
    story.append(PageBreak())

    # ===== PAGE 3: Thermal Power Curve (Visual-only chart values!) =====
    story.append(Paragraph("3. Thermisches Betriebsverhalten & Ladeleistungs-Kennlinie", h1))
    story.append(Paragraph(
        "Die zulässige Ladeleistung des BPT-4000 wird dynamisch in Abhängigkeit der gemessenen "
        "Zelltemperatur geregelt, um thermisches Durchgehen zu verhindern. Die verbindlichen Grenzwerte "
        "für Peak-Betrieb, Derating-Einsatzpunkt und Notabschaltung sind der nachfolgenden Messkurve "
        "direkt zu entnehmen (siehe auch Umgebungs-Derating in Fußnote *2 auf Seite 4).",
        body,
    ))
    story.append(Spacer(1, 6))
    story.append(RLImage(_make_thermal_curve_png(), width=170 * mm, height=100 * mm))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Prüfprotokoll-Anmerkung: Die Kurve wurde am 02.12.2026 im Standard-Kühlprofil validiert. "
        "Ein Vergleich der vier verfügbaren Kühlprofile findet sich in Abbildung 2 auf Seite 7.",
        body,
    ))
    story.append(PageBreak())

    # ===== PAGE 4: Technical Specs + Tiny Footnote *2 =====
    story.append(Paragraph("4. Technische Spezifikationen & Betriebsgrenzen", h1))
    story.append(Paragraph(
        "Die folgende Tabelle definiert die elektrischen, mechanischen und betrieblichen Nenndaten des BPT-4000:",
        body,
    ))
    spec_table = Table(
        [
            ["Parameter", "Nennwert / Bereich", "Toleranz / Bedingung", "Hinweis"],
            ["DC-Nennspannung", "200 V – 1.000 V DC", "±0,05 % FS", "Zweiquadranten-Betrieb"],
            ["Max. Dauerleistung", "400 kW (*2)", "bei 20–38 °C Umgebung", "Siehe Fußnote *2"],
            ["Max. Kurzzeit-Peak", "420 kW (max. 180 s)", "abhängig von Zelltemp.", "Siehe Kennlinie S. 3"],
            ["DC-Nennstrom", "±600 A", "±0,1 % FS", "Flüssigkeitsgekühlte Kabel"],
            ["Abtastrate DAQ-900", "10 kHz synchron", "64 NTC + 16 Spannungskanäle", "Zeitsync PTP v2"],
            ["Not-Aus-Abschaltzeit", "< 12 ms", "SIL-3 / PL e", "Zweikanalige Schütze"],
            ["Standard-Kalibrierintervall", "180 Tage (*2)", "DAkkS-rückführbar", "Siehe Fußnote *2"],
            ["Zul. Umgebungstemperatur", "15 °C – 45 °C", "Rel. Feuchte < 75 % n. k.", "Hallenklimatisierung"],
        ],
        colWidths=[46 * mm, 42 * mm, 46 * mm, 40 * mm],
    )
    spec_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("PADDING", (0, 0), (-1, -1), 5.5),
    ]))
    story.append(spec_table)
    story.append(Spacer(1, 88 * mm))
    story.append(Paragraph(
        "<b>*1</b> Alle Messwerte beziehen sich auf den kalibrierten Auslieferungszustand ab Werk Berlin-Nord.<br/>"
        "<b>*2 Wichtige Ausnahmeregelung (Umgebungs-Derating):</b> Bei dauerhaften Umgebungstemperaturen oberhalb "
        "von <b>38 °C</b> gilt zwingend ein <b>Dauerleistungs-Derating von -15 %</b> (maximal 340 kW statt 400 kW) "
        "sowie ein <b>verkürztes Kalibrierintervall von 90 Tagen</b> (statt 180 Tagen). Bei Missachtung erlischt die Gewährleistung.",
        small_fn,
    ))
    story.append(PageBreak())

    # ===== PAGE 5: Color-Coded Visual Test Matrix =====
    story.append(Paragraph("5. Abnahme-Prüfmatrix (Stand 04.12.2026)", h1))
    story.append(Paragraph(
        "Die Ergebnisse der Werksabnahme (FAT) sind in der nachfolgenden visuell codierten Prüfmatrix "
        "dokumentiert. Maßgeblich für die Freigabeentscheidung ist der jeweilige Ampelstatus (siehe auch "
        "Vorab-Freigabe-Stempel auf Seite 8).",
        body,
    ))
    story.append(Spacer(1, 6))
    story.append(RLImage(_make_color_status_matrix_png(), width=172 * mm, height=103 * mm))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Hinweis zur Nachverfolgung: Alle nicht-grünen Prüfpunkte müssen vor dem Start des regulären "
        "3-Schicht-Dauerbetriebs im Maßnahmenplan abgeschlossen werden.",
        body,
    ))
    story.append(PageBreak())

    # ===== PAGE 6: Cybersecurity & Governance Requirements =====
    story.append(Paragraph("6. Cybersecurity-, Datenschutz- & KI-Governance-Anforderungen", h1))
    story.append(Paragraph(
        "Da auf dem BPT-4000 unveröffentlichte Zellchemien und proprietäre BMS-Parameter geprüft werden, "
        "gelten verbindliche Anforderungen gemäß <b>ISO/SAE 21434</b> und interner Datensouveränitäts-Richtlinie:",
        body,
    ))
    sec_points = [
        "<b>Striktes Cloud-Verbot (On-Premise Only):</b> Weder Messreihen noch Prüfberichte dürfen an externe Cloud-APIs übertragen werden. KI-gestützte Auswertungen laufen ausschließlich lokal in Zone C (vgl. Architekturdiagramm Seite 2).",
        "<b>Unveränderliche Audit-Logs:</b> Sämtliche Prüfparameter, Grenzwertänderungen (inkl. Derating-Aktivierungen gemäß Seite 4) und KI-Abfragen werden mit SHA-256-Prüfsumme für mindestens <b>7 Jahre</b> revisionssicher archiviert.",
        "<b>Least-Privilege-Prinzip für KI-Agenten:</b> Der lokale Inference-Node in Zone C besitzt ausschließlich <i>Lesezugriff</i> auf den Audit-Store. Schreib- oder Steuerbefehle in Richtung OT-Zone (VLAN 10) sind physisch durch die Datendiode unterbunden.",
        "<b>Prompt-Injection-Schutz:</b> Externe Zulieferer-PDFs werden vor der Auswertung isoliert als Seitenbilder gerendert; eingebettete Skripte, aktive PDF-Formulare und unsichtbare Text-Layer werden blockiert.",
    ]
    for pt in sec_points:
        story.append(Paragraph(f"• {pt}", body))
    story.append(PageBreak())

    # ===== PAGE 7: Bar Chart — Cooling Profiles Comparison =====
    story.append(Paragraph("7. Benchmark der vier Kühlsystem-Betriebsprofile", h1))
    story.append(Paragraph(
        "Zur Optimierung zwischen Energieeffizienz und thermischer Homogenität im Batteriepack wurden "
        "vier Betriebsprofile im standardisierten 2-Stunden-Belastungszyklus vermessen. Die genauen "
        "Messergebnisse für Energieverbrauch und maximale Temperaturspreizung sind direkt in Abbildung 2 dargestellt:",
        body,
    ))
    story.append(Spacer(1, 6))
    story.append(RLImage(_make_cooling_barchart_png(), width=172 * mm, height=92 * mm))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Empfehlung der Versuchsabteilung: Für Serien-Validierungen bietet das Profil 'Standard' den besten "
        "Kompromiss; für hochdynamische Zell-Grenztests mit strenger ΔT-Vorgabe (< 2,5 K) ist ausschließlich "
        "das Profil 'Boost' freigegeben.",
        body,
    ))
    story.append(PageBreak())

    # ===== PAGE 8: BOM / Budget + Approval Stamp =====
    story.append(Paragraph("8. Projektbudget, Stückliste (BOM) & Abschluss-Freigabe", h1))
    story.append(Paragraph("Übersicht der freigegebenen Investitionskosten (netto, Stand 04.12.2026):", body))
    bom_table = Table(
        [
            ["Pos.", "Komponente / Gewerk", "Menge", "Einzelpreis (EUR)", "Gesamt (EUR)"],
            ["10", "HV-Leistungselektronik 1000 V / 420 kW", "1", "118.000", "118.000"],
            ["20", "Klimaprüfkammer inkl. 4-Profil-Kühlkreis", "1", "74.500", "74.500"],
            ["30", "SPS Safety-Controller SIL-3 + DAQ-900", "1", "41.200", "41.200"],
            ["40", "Hardware-Datendiode & OT-Firewall", "1", "16.800", "16.800"],
            ["50", "Lokaler KI-Auswertungsknoten (96 GB Unified Memory)", "1", "9.500", "9.500"],
            ["60", "Inbetriebnahme, EMV-Abnahme & DAkkS-Erstkalibrierung", "1", "24.500", "24.500"],
            ["", "Gesamtsumme Projektbudget (netto)", "", "", "284.500 EUR"],
        ],
        colWidths=[14 * mm, 88 * mm, 16 * mm, 28 * mm, 28 * mm],
    )
    bom_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#E2E8F0")),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(bom_table)
    story.append(Spacer(1, 18))
    story.append(Paragraph("Offizieller Abnahme-Status:", h2))
    story.append(RLImage(_make_approval_stamp_png(), width=118 * mm, height=42 * mm))

    doc.build(story)
    return out
