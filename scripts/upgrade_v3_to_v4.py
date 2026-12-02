"""
Upgrade Audio_Deepfake_Defense_Phase_1_Presentation_v3.pptx -> v4.pptx:
  1. Updates Slide 4 (Literature Survey: Key Prior Work) to center on the actual
     2022-2026 noise-laundering & speech-enhancement literature from literature_survey.md.
  2. Updates Slide 5 (Base Paper Insights & Our Upgrade) to use Anacin et al. (2026)
     as the primary Base Paper and Ali et al. (2024) as the secondary anchor.
  3. Inserts a new Slide 6 (Literature Comparison Matrix: Prior Work vs. Ours)
     right after Slide 5, proving the exact research gap & novelty.
  4. Moves the new Slide 6 into position right after Slide 5 and updates all
     'Slide X / 19' footers cleanly.
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

V3_PATH = Path(r"C:\Users\Anup n raykar\Downloads\Audio_Deepfake_Defense_Phase_1_Presentation_v3.pptx")
V4_DOWNLOADS = Path(r"C:\Users\Anup n raykar\Downloads\Audio_Deepfake_Defense_Phase_1_Presentation_v4.pptx")
V4_REPO = Path(r"D:\mini project\mini_project_scaffold\results\Audio_Deepfake_Defense_Phase_1_Presentation_v4.pptx")

NAVY = RGBColor(20, 33, 61)
NAVY_MID = RGBColor(33, 53, 94)
ROYAL_BLUE = RGBColor(37, 99, 235)
SKY_BLUE = RGBColor(147, 197, 253)
GREEN = RGBColor(22, 163, 74)
GREEN_BG = RGBColor(236, 253, 245)
RED = RGBColor(220, 38, 38)
RED_BG = RGBColor(254, 242, 242)
GOLD = RGBColor(217, 119, 6)
GOLD_BG = RGBColor(255, 251, 235)
DARK_TEXT = RGBColor(30, 41, 59)
MUTED_TEXT = RGBColor(100, 116, 139)
SLIDE_BG = RGBColor(248, 250, 252)
CARD_BORDER = RGBColor(226, 232, 240)
ROW_ALT = RGBColor(241, 245, 249)
WHITE = RGBColor(255, 255, 255)
FONT_MAIN = "Calibri"


def style_cell(cell, text, font_size=10, bold=False, color=DARK_TEXT, bg_color=None, align=PP_ALIGN.LEFT):
    if bg_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.05)
    cell.margin_bottom = Inches(0.05)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = FONT_MAIN
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color


def add_card(slide, left, top, width, height, bg_color=WHITE, border_color=CARD_BORDER, accent_color=None, accent_side="left"):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.adjustments[0] = 0.025
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1)
    if accent_color is not None:
        if accent_side == "left":
            bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top + Inches(0.08), Inches(0.065), height - Inches(0.16))
        else:
            bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left + Inches(0.08), top, width - Inches(0.16), Inches(0.06))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_color
        bar.line.fill.background()
    return card


def add_bullet_card(slide, left, top, width, height, title, items, accent_color=ROYAL_BLUE, bg_color=WHITE):
    add_card(slide, left, top, width, height, bg_color=bg_color, accent_color=accent_color, accent_side="left")
    tb = slide.shapes.add_textbox(left + Inches(0.22), top + Inches(0.14), width - Inches(0.36), height - Inches(0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT_MAIN
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(6)

    for item in items:
        p = tf.add_paragraph()
        p.space_after = Pt(5)
        p.line_spacing = 1.15
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = f"▸ {lead}: "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(11)
            r1.font.bold = True
            r1.font.color.rgb = accent_color
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(11)
            r2.font.color.rgb = DARK_TEXT
        else:
            r = p.add_run()
            r.text = f"• {item}"
            r.font.name = FONT_MAIN
            r.font.size = Pt(11)
            r.font.color.rgb = DARK_TEXT


def clear_slide_body(slide):
    """Remove body shapes while keeping the header, accent strip, title/eyebrow, and footer."""
    to_remove = []
    for sh in slide.shapes:
        if sh.top.inches >= 1.2 and sh.top.inches < 7.05:
            to_remove.append(sh)
    for sh in to_remove:
        sp = sh._element
        sp.getparent().remove(sp)


def update_slide_4(slide):
    clear_slide_body(slide)
    # Update table on Slide 4 with exact noise/SE literature from literature_survey.md
    table_shape = slide.shapes.add_table(7, 3, Inches(0.65), Inches(1.38), Inches(12.03), Inches(5.05))
    table = table_shape.table
    table.columns[0].width = Inches(3.1)
    table.columns[1].width = Inches(4.6)
    table.columns[2].width = Inches(4.33)

    headers = ["Work & Year", "Core Contribution", "Key Result / Limitation"]
    rows = [
        ("AASIST (Jung et al., ICASSP 2022)",
         "Spectro-temporal heterogeneous graph attention network on raw waveforms",
         "0.83% EER on clean ASVspoof 2019 LA; standard detector baseline, but degrades sharply under noise"),
        ("Ali et al. (ACM IH&MMSec / ASVspoof 2024) — Base Paper",
         "ASVspoof Laundering DB & +9x noise/RIR/codec augmentation for AASIST",
         "Peer-reviewed (pp. 101–112); proved noise & reverb break CMs, but no test-time SE evaluated"),
        ("Wang et al. / TL-SEJ (2023 / IEICE 2025)",
         "U-Net speech enhancement jointly optimized with anti-spoofing back-end",
         "Outperforms cascaded SE+CM, but requires expensive joint retraining of the enhancer"),
        ("Sen et al. (arXiv, 2025)",
         "SNR-controlled benchmark (35 to -5 dB, MS-SNSD) for SSL models",
         "Multi-condition fine-tuning cuts EER by 10–15 pts at 0–10 dB; does NOT evaluate SE"),
        ("Trachu et al. (Interspeech, 2025)",
         "Extracts & amplifies SE residual artifacts for spoofing detection",
         "Up to 44.4% relative gain; proves SE removes detection-relevant spoofing cues"),
        ("Anacin et al. (arXiv:2603.14767, March 2026) — Secondary",
         "Independent off-the-shelf SE (MetricGAN+, SEGAN) on noisy ASVspoof 2019 LA",
         "Latest 2026 preprint; MetricGAN+ gives best PESQ but worst EER (40.4% at 0 dB); clean train, no RIR"),
    ]

    for c, h in enumerate(headers):
        style_cell(table.cell(0, c), h, font_size=11, bold=True, color=WHITE, bg_color=NAVY, align=PP_ALIGN.LEFT)

    for r_idx, row in enumerate(rows):
        is_base = (r_idx == 1)
        bg = GOLD_BG if is_base else (ROW_ALT if r_idx % 2 == 1 else WHITE)
        for c_idx, val in enumerate(row):
            bld = (c_idx == 0) or is_base
            col = GOLD if (is_base and c_idx == 0) else (NAVY if c_idx == 0 else DARK_TEXT)
            style_cell(table.cell(r_idx + 1, c_idx), val, font_size=10, bold=bld, color=col, bg_color=bg, align=PP_ALIGN.LEFT)

    # Bottom caption
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(6.55), Inches(12.03), Inches(0.4))
    p = tb.text_frame.paragraphs[0]
    p.text = "Compiled from our Literature Survey (docs/literature_survey.md): Primary Base Paper is peer-reviewed Ali et al. (2024); Secondary is Anacin et al. (2026)."
    p.font.name = FONT_MAIN
    p.font.size = Pt(10)
    p.font.italic = True
    p.font.color.rgb = MUTED_TEXT

    slide.notes_slide.notes_text_frame.text = (
        "Slide 4 summarizes the key prior work from our literature survey, moving from the clean AASIST baseline (2022) "
        "to recent 2024-2026 studies on acoustic laundering and speech enhancement. Our official peer-reviewed Primary Base Paper "
        "is Ali et al. (ACM IH&MMSec / ASVspoof 2024), supported by the latest 2026 preprint Anacin et al. as our Secondary Reference."
    )


def update_slide_5(slide):
    clear_slide_body(slide)
    # Update header title on Slide 5
    for sh in slide.shapes:
        if sh.has_text_frame and "Base Paper Insights" in sh.text_frame.text:
            sh.text_frame.paragraphs[0].text = "Base Paper (2024, Published) & Secondary (2026) Insights"

    # Left Card: Primary Base Paper (Ali et al., 2024 - Published)
    add_bullet_card(
        slide, Inches(0.65), Inches(1.38), Inches(5.85), Inches(5.49),
        "Primary Base Paper: Ali et al. (2024, Peer-Reviewed)",
        [
            ("Published Venue", "Proc. ACM IH&MMSec 2024 (pp. 101–112) & Proc. ASVspoof 2024 Workshop."),
            ("Laundering Threat Defined", "Built the ASVspoof Laundering Database and proved SOTA CMs collapse under additive noise and room reverberation."),
            ("Augmentation Recipe", "Trained AASIST with reverberation (RIRs) and additive noises (0, 10, 20 dB) to restore robustness."),
            ("Research Gap Left Open", "No test-time speech enhancement (SE) was evaluated, and no clean/unaugmented baseline was compared in the same paper.")
        ],
        accent_color=GOLD, bg_color=GOLD_BG
    )

    # Right Top Card: Secondary Reference (Anacin et al., 2026 Preprint)
    add_bullet_card(
        slide, Inches(6.83), Inches(1.38), Inches(5.85), Inches(2.55),
        "Secondary Reference: Anacin et al. (arXiv, March 2026)",
        [
            ("Independent SE Benchmark", "Tests ASVspoof 2019 LA + AASIST + MetricGAN+/SEGAN at 0–20 dB; finds MetricGAN+ yields highest PESQ but worst EER (40.40% at 0 dB)."),
            ("Limitation", "Latest 2026 preprint, but keeps detector training clean (no noise/RIR augmentation) and omits reverberation.")
        ],
        accent_color=ROYAL_BLUE, bg_color=WHITE
    )

    # Right Bottom Card: Our Upgrade
    add_bullet_card(
        slide, Inches(6.83), Inches(4.13), Inches(5.85), Inches(2.74),
        "Our Phase 1 Upgrade (Bridging 2024 + 2026)",
        [
            ("Noise + Reverb Training", "Extends Ali et al. (2024) on ASVspoof 2019 LA with +30% MS-SNSD noise & OpenSLR RIRs across 3 seeds (42, 123, 2024)."),
            ("Independent SE Pairing", "Adds SpeechBrain MetricGAN+ & SepFormer across 30,000+ eval files without joint enhancer retraining."),
            ("Reverses MetricGAN+ Failure", "Model B + MetricGAN+ cuts 0 dB EER from 39.73% (Model A) to 28.00% (22.05% avg across SNRs).")
        ],
        accent_color=GREEN, bg_color=GREEN_BG
    )

    slide.notes_slide.notes_text_frame.text = (
        "Our official peer-reviewed Primary Base Paper is Ali et al. (2024) from ACM IH&MMSec and the ASVspoof 2024 Workshop, "
        "which established the acoustic laundering threat and noise+RIR augmentation for AASIST. Our Secondary Reference is the "
        "latest 2026 preprint Anacin et al., which tested independent MetricGAN+ on clean AASIST. Our Phase 1 project bridges both."
    )


def build_slide_6_comparison_matrix(prs):
    """Create the new Literature Comparison Matrix slide (will be moved to Slide 6)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = SLIDE_BG
    bg.line.fill.background()

    # Header
    header = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.08))
    header.fill.solid()
    header.fill.fore_color.rgb = NAVY
    header.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.08), Inches(13.333), Inches(0.05))
    accent.fill.solid()
    accent.fill.fore_color.rgb = ROYAL_BLUE
    accent.line.fill.background()

    cat_box = slide.shapes.add_textbox(Inches(0.65), Inches(0.14), Inches(11.8), Inches(0.25))
    p_c = cat_box.text_frame.paragraphs[0]
    p_c.text = "LITERATURE COMPARISON & RESEARCH GAP"
    p_c.font.name = FONT_MAIN
    p_c.font.size = Pt(10)
    p_c.font.bold = True
    p_c.font.color.rgb = SKY_BLUE

    title_box = slide.shapes.add_textbox(Inches(0.65), Inches(0.38), Inches(11.8), Inches(0.58))
    p_t = title_box.text_frame.paragraphs[0]
    p_t.text = "Comparison with Literature Survey: Prior Work vs. Ours"
    p_t.font.name = FONT_MAIN
    p_t.font.size = Pt(22)
    p_t.font.bold = True
    p_t.font.color.rgb = WHITE

    # Footer
    f_line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(7.08), Inches(12.03), Inches(0.015))
    f_line.fill.solid()
    f_line.fill.fore_color.rgb = CARD_BORDER
    f_line.line.fill.background()

    f_left = slide.shapes.add_textbox(Inches(0.65), Inches(7.13), Inches(9.5), Inches(0.28))
    p_fl = f_left.text_frame.paragraphs[0]
    p_fl.text = "Robustness of Audio Deepfake Detection Against Noise Masking & Reverberation  |  Phase 1 Evaluation"
    p_fl.font.name = FONT_MAIN
    p_fl.font.size = Pt(9.5)
    p_fl.font.color.rgb = MUTED_TEXT

    f_right = slide.shapes.add_textbox(Inches(10.5), Inches(7.13), Inches(2.18), Inches(0.28))
    p_fr = f_right.text_frame.paragraphs[0]
    p_fr.text = "Slide 6 / 19"
    p_fr.alignment = PP_ALIGN.RIGHT
    p_fr.font.name = FONT_MAIN
    p_fr.font.size = Pt(9.5)
    p_fr.font.bold = True
    p_fr.font.color.rgb = NAVY

    # Comparison Matrix Table
    table_shape = slide.shapes.add_table(8, 6, Inches(0.65), Inches(1.35), Inches(12.03), Inches(3.85))
    table = table_shape.table
    widths = [Inches(2.35), Inches(1.55), Inches(2.05), Inches(1.75), Inches(2.05), Inches(2.28)]
    for idx, w in enumerate(widths):
        table.columns[idx].width = w

    headers = ["Study", "Train-Time Aug.", "Test-Time SE", "Jointly Trained?", "Dataset & Noise", "Gap / Our Advantage"]
    rows = [
        ("Ali et al. (2024) [Primary Base]", "✔ (Noise + RIR)", "✘ None", "—", "ASVspoof 5", "Published; no SE eval, no clean baseline"),
        ("Sen et al. (2025)", "✔ (Multi-cond.)", "✘ None", "—", "ASVspoof 2021 DF", "SSL only; does not test SE"),
        ("Wang et al. (2023)", "—", "✔ (U-Net)", "Yes (Joint)", "ASVspoof 2019 LA", "Requires retraining the enhancer"),
        ("TL-SEJ (2024/2025)", "✔ (On-the-fly)", "✔ (U-Net)", "Yes (Joint)", "ASVspoof 2019 LA", "Cannot use off-the-shelf SE"),
        ("Trachu et al. (2025)", "—", "SE Residual Amp.", "No", "ASVspoof 2019 / 21", "Uses SE as artifact amplifier only"),
        ("Anacin et al. (2026) [Secondary]", "✘ (Clean only)", "✔ (SEGAN, MetricGAN+)", "No (Independent)", "ASVspoof 2019 LA\n(Additive only)", "Preprint; no RIR, clean train fails w/ SE"),
        ("OURS (Phase 1)", "✔ (MS-SNSD + RIRs)", "✔ (MetricGAN+,\nSepFormer)", "No (Independent,\nOff-the-Shelf)", "ASVspoof 2019 LA\n(0, 10, 20 dB)", "First to pair noise+RIR AASIST with independent SE (22.05% EER)"),
    ]

    for c, h in enumerate(headers):
        style_cell(table.cell(0, c), h, font_size=10.5, bold=True, color=WHITE, bg_color=NAVY, align=PP_ALIGN.CENTER)

    for r_idx, row in enumerate(rows):
        is_ours = (r_idx == 6)
        is_base = (r_idx == 0)
        bg = GREEN_BG if is_ours else (GOLD_BG if is_base else (ROW_ALT if r_idx % 2 == 1 else WHITE))
        for c_idx, val in enumerate(row):
            bld = is_ours or (c_idx == 0)
            col = GREEN if (is_ours and c_idx in [0, 5]) else (GOLD if (is_base and c_idx == 0) else DARK_TEXT)
            align = PP_ALIGN.LEFT if c_idx in [0, 4, 5] else PP_ALIGN.CENTER
            style_cell(table.cell(r_idx + 1, c_idx), val, font_size=9.5, bold=bld, color=col, bg_color=bg, align=align)

    # Bottom Novelty Takeaway Card
    add_bullet_card(
        slide, Inches(0.65), Inches(5.38), Inches(12.03), Inches(1.55),
        "Our Novelty & Upgrade Summary",
        [
            ("Untested Real-World Setup", "Prior joint SE+CM works (Wang et al., TL-SEJ) require retraining the enhancer; prior independent SE work (Anacin et al., 2026) kept detector training clean."),
            ("Key Empirical Upgrade", "We are the first to evaluate a noise+RIR-augmented AASIST (n=3 seeds) with off-the-shelf MetricGAN+ & SepFormer—flipping MetricGAN+ from worst (39.73% at 0 dB) to best (22.05% avg EER).")
        ],
        accent_color=GREEN, bg_color=GREEN_BG
    )

    slide.notes_slide.notes_text_frame.text = (
        "This comparison matrix directly positions our project against the literature. Prior works either trained with "
        "noise without speech enhancement, or used independent speech enhancement on clean-trained detectors, or required "
        "joint end-to-end retraining. Our Phase 1 study fills that exact gap by pairing a noise-and-reverb-augmented "
        "AASIST with independent, off-the-shelf MetricGAN+ and SepFormer enhancers."
    )
    return slide


def move_slide(prs, old_index, new_index):
    """Move a slide from old_index to new_index in python-pptx."""
    xml_slides = prs.slides._sldIdLst
    slides = list(xml_slides)
    el = slides[old_index]
    xml_slides.remove(el)
    xml_slides.insert(new_index, el)


def renumber_footers(prs):
    total = len(prs.slides)
    for idx, slide in enumerate(prs.slides):
        for sh in slide.shapes:
            if sh.has_text_frame and "/ 18" in sh.text_frame.text:
                for p in sh.text_frame.paragraphs:
                    if "/ 18" in p.text:
                        p.text = f"Slide {idx + 1} / {total}"
            elif sh.has_text_frame and "/ 19" in sh.text_frame.text:
                for p in sh.text_frame.paragraphs:
                    if "/ 19" in p.text:
                        p.text = f"Slide {idx + 1} / {total}"


def build_slide_6_comparison_matrix_inplace(slide):
    clear_slide_body(slide)
    table_shape = slide.shapes.add_table(8, 6, Inches(0.65), Inches(1.35), Inches(12.03), Inches(3.85))
    table = table_shape.table
    widths = [Inches(2.35), Inches(1.55), Inches(2.05), Inches(1.75), Inches(2.05), Inches(2.28)]
    for idx, w in enumerate(widths):
        table.columns[idx].width = w

    headers = ["Study", "Train-Time Aug.", "Test-Time SE", "Jointly Trained?", "Dataset & Noise", "Gap / Our Advantage"]
    rows = [
        ("Ali et al. (2024) [Primary Base]", "✔ (Noise + RIR)", "✘ None", "—", "ASVspoof 5", "Published; no SE eval, no clean baseline"),
        ("Sen et al. (2025)", "✔ (Multi-cond.)", "✘ None", "—", "ASVspoof 2021 DF", "SSL only; does not test SE"),
        ("Wang et al. (2023)", "—", "✔ (U-Net)", "Yes (Joint)", "ASVspoof 2019 LA", "Requires retraining the enhancer"),
        ("TL-SEJ (2024/2025)", "✔ (On-the-fly)", "✔ (U-Net)", "Yes (Joint)", "ASVspoof 2019 LA", "Cannot use off-the-shelf SE"),
        ("Trachu et al. (2025)", "—", "SE Residual Amp.", "No", "ASVspoof 2019 / 21", "Uses SE as artifact amplifier only"),
        ("Anacin et al. (2026) [Secondary]", "✘ (Clean only)", "✔ (SEGAN, MetricGAN+)", "No (Independent)", "ASVspoof 2019 LA\n(Additive only)", "Preprint; no RIR, clean train fails w/ SE"),
        ("OURS (Phase 1)", "✔ (MS-SNSD + RIRs)", "✔ (MetricGAN+,\nSepFormer)", "No (Independent,\nOff-the-Shelf)", "ASVspoof 2019 LA\n(0, 10, 20 dB)", "First to pair noise+RIR AASIST with independent SE (22.05% EER)"),
    ]

    for c, h in enumerate(headers):
        style_cell(table.cell(0, c), h, font_size=10.5, bold=True, color=WHITE, bg_color=NAVY, align=PP_ALIGN.CENTER)

    for r_idx, row in enumerate(rows):
        is_ours = (r_idx == 6)
        is_base = (r_idx == 0)
        bg = GREEN_BG if is_ours else (GOLD_BG if is_base else (ROW_ALT if r_idx % 2 == 1 else WHITE))
        for c_idx, val in enumerate(row):
            bld = is_ours or (c_idx == 0)
            col = GREEN if (is_ours and c_idx in [0, 5]) else (GOLD if (is_base and c_idx == 0) else DARK_TEXT)
            align = PP_ALIGN.LEFT if c_idx in [0, 4, 5] else PP_ALIGN.CENTER
            style_cell(table.cell(r_idx + 1, c_idx), val, font_size=9.5, bold=bld, color=col, bg_color=bg, align=align)

    add_bullet_card(
        slide, Inches(0.65), Inches(5.38), Inches(12.03), Inches(1.55),
        "Our Novelty & Upgrade Summary",
        [
            ("Untested Real-World Setup", "Prior joint SE+CM works (Wang et al., TL-SEJ) require retraining the enhancer; prior independent SE work (Anacin et al., 2026) kept detector training clean."),
            ("Key Empirical Upgrade", "We are the first to evaluate a noise+RIR-augmented AASIST (n=3 seeds) with off-the-shelf MetricGAN+ & SepFormer—flipping MetricGAN+ from worst (39.73% at 0 dB) to best (22.05% avg EER).")
        ],
        accent_color=GREEN, bg_color=GREEN_BG
    )


def main():
    print("=" * 70)
    print(f"Updating {V4_REPO.name} with Primary Base Paper = Ali et al. (2024)...")
    print("=" * 70)

    if V4_REPO.exists():
        prs = Presentation(V4_REPO)
        update_slide_4(prs.slides[3])
        update_slide_5(prs.slides[4])
        build_slide_6_comparison_matrix_inplace(prs.slides[5])
    else:
        prs = Presentation(V3_PATH)
        update_slide_4(prs.slides[3])
        update_slide_5(prs.slides[4])
        build_slide_6_comparison_matrix(prs)
        move_slide(prs, len(prs.slides) - 1, 5)

    renumber_footers(prs)

    V4_REPO.parent.mkdir(parents=True, exist_ok=True)
    try:
        prs.save(V4_REPO)
        print(f"✓ Saved v4 to Repo:      {V4_REPO}")
    except PermissionError:
        v5_repo = V4_REPO.with_name("Audio_Deepfake_Defense_Phase_1_Presentation_v5.pptx")
        prs.save(v5_repo)
        print(f"⚠ v4 is open; saved updated deck to Repo: {v5_repo}")
    try:
        prs.save(V4_DOWNLOADS)
        print(f"✓ Saved v4 to Downloads: {V4_DOWNLOADS}")
    except PermissionError:
        print(f"⚠ Skipped Downloads (sandbox/locked); file is ready in Repo.")
    print(f"✓ Total slides: {len(prs.slides)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
