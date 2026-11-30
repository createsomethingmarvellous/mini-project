"""
Build Polished, Project-Tailored Phase 1 PowerPoint Deck (.pptx)
Designed with proper executive typography, crisp card geometry, accent bars,
vertically centered tables, framed 300-DPI charts, native architecture diagram,
dynamic slide numbering, and embedded speaker notes.

Outputs:
  - C:\\Users\\Anup n raykar\\Downloads\\presentation_all_individual_charts (1)\\Audio_Deepfake_Defense_Phase_1_Presentation.pptx
  - D:\\mini project\\mini_project_scaffold\\results\\Audio_Deepfake_Defense_Phase_1_Presentation.pptx
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
FIGURES_DIR = REPO_DIR / "results" / "figures"
OUTPUT_REPO = REPO_DIR / "results" / "Audio_Deepfake_Defense_Phase_1_Presentation.pptx"
DOWNLOADS_DIR = Path(r"C:\Users\Anup n raykar\Downloads\presentation_all_individual_charts (1)")
OUTPUT_DOWNLOADS = DOWNLOADS_DIR / "Audio_Deepfake_Defense_Phase_1_Presentation.pptx"
ARTIFACTS_DIR = Path(r"C:\Users\Anup n raykar\.gemini\antigravity\brain\6128d0b2-e17e-47e2-a214-60d399ccc855")

# ----------------------------------------------------------------------
# Refined Executive Color Palette
# ----------------------------------------------------------------------
NAVY = RGBColor(20, 33, 61)           # #14213D Deep Slate Navy
NAVY_MID = RGBColor(33, 53, 94)       # #21355E Elevated Navy for dark cards
ROYAL_BLUE = RGBColor(37, 99, 235)    # #2563EB Crisp Modern Blue
SKY_BLUE = RGBColor(147, 197, 253)    # #93C5FD Eyebrow / Accent on dark
GREEN = RGBColor(22, 163, 74)         # #16A34A Emerald Success
GREEN_BG = RGBColor(236, 253, 245)    # #ECFDF5 Soft Mint
RED = RGBColor(220, 38, 38)           # #DC2626 Alert / Baseline Collapse
RED_BG = RGBColor(254, 242, 242)      # #FEF2F2 Soft Rose
GOLD = RGBColor(217, 119, 6)          # #D97706 Amber / Discovery
GOLD_BG = RGBColor(255, 251, 235)     # #FFFBEB Soft Cream
DARK_TEXT = RGBColor(30, 41, 59)      # #1E293B Slate 800
MUTED_TEXT = RGBColor(100, 116, 139)  # #64748B Slate 500
SLIDE_BG = RGBColor(248, 250, 252)    # #F8FAFC Crisp Off-White Canvas
CARD_BORDER = RGBColor(226, 232, 240) # #E2E8F0 Subtle Slate 200
ROW_ALT = RGBColor(241, 245, 249)     # #F1F5F9 Slate 100
WHITE = RGBColor(255, 255, 255)
FONT_MAIN = "Calibri"

TOTAL_SLIDES = 14


# ----------------------------------------------------------------------
# Styling & Layout Helpers
# ----------------------------------------------------------------------

def set_slide_bg(slide, color=SLIDE_BG):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()


def create_base_slide(prs, slide_num, title_text, category_text):
    """Creates a clean light-canvas slide with executive header, accent strip, and numbered footer."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, SLIDE_BG)

    # Header bar
    header = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.08))
    header.fill.solid()
    header.fill.fore_color.rgb = NAVY
    header.line.fill.background()

    # Thin accent strip below header
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.08), Inches(13.333), Inches(0.05))
    accent.fill.solid()
    accent.fill.fore_color.rgb = ROYAL_BLUE
    accent.line.fill.background()

    # Eyebrow label
    cat_box = slide.shapes.add_textbox(Inches(0.65), Inches(0.14), Inches(11.8), Inches(0.25))
    tf_c = cat_box.text_frame
    tf_c.margin_left = tf_c.margin_top = tf_c.margin_right = tf_c.margin_bottom = 0
    p_c = tf_c.paragraphs[0]
    p_c.text = category_text.upper()
    p_c.font.name = FONT_MAIN
    p_c.font.size = Pt(10)
    p_c.font.bold = True
    p_c.font.color.rgb = SKY_BLUE

    # Main slide title
    title_box = slide.shapes.add_textbox(Inches(0.65), Inches(0.38), Inches(11.8), Inches(0.58))
    tf_t = title_box.text_frame
    tf_t.margin_left = tf_t.margin_top = tf_t.margin_right = tf_t.margin_bottom = 0
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    p_t.text = title_text
    p_t.font.name = FONT_MAIN
    p_t.font.size = Pt(22)
    p_t.font.bold = True
    p_t.font.color.rgb = WHITE

    # Footer divider line
    f_line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(7.08), Inches(12.03), Inches(0.015))
    f_line.fill.solid()
    f_line.fill.fore_color.rgb = CARD_BORDER
    f_line.line.fill.background()

    # Footer left text
    f_left = slide.shapes.add_textbox(Inches(0.65), Inches(7.13), Inches(9.5), Inches(0.28))
    tf_fl = f_left.text_frame
    tf_fl.margin_left = tf_fl.margin_top = tf_fl.margin_right = tf_fl.margin_bottom = 0
    p_fl = tf_fl.paragraphs[0]
    p_fl.text = "Robustness of Audio Deepfake Detection Against Noise Masking & Reverberation  |  Phase 1 Evaluation"
    p_fl.font.name = FONT_MAIN
    p_fl.font.size = Pt(9.5)
    p_fl.font.color.rgb = MUTED_TEXT

    # Footer right slide number
    f_right = slide.shapes.add_textbox(Inches(10.5), Inches(7.13), Inches(2.18), Inches(0.28))
    tf_fr = f_right.text_frame
    tf_fr.margin_left = tf_fr.margin_top = tf_fr.margin_right = tf_fr.margin_bottom = 0
    p_fr = tf_fr.paragraphs[0]
    p_fr.text = f"Slide {slide_num} / {TOTAL_SLIDES}"
    p_fr.alignment = PP_ALIGN.RIGHT
    p_fr.font.name = FONT_MAIN
    p_fr.font.size = Pt(9.5)
    p_fr.font.bold = True
    p_fr.font.color.rgb = NAVY

    return slide


def add_card(slide, left, top, width, height, bg_color=WHITE, border_color=CARD_BORDER, accent_color=None, accent_side="left"):
    """Draws a crisp, minimally rounded card with optional colored accent bar."""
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


def add_framed_chart(slide, img_name, left, top, width, height):
    """Places a PNG chart centered inside a crisp white card frame."""
    add_card(slide, left, top, width, height, bg_color=WHITE, border_color=CARD_BORDER)
    img_path = FIGURES_DIR / img_name
    if not img_path.exists():
        return
    pad = Inches(0.12)
    max_w = width - 2 * pad
    max_h = height - 2 * pad

    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih

    if max_w / max_h > aspect:
        disp_h = max_h
        disp_w = disp_h * aspect
    else:
        disp_w = max_w
        disp_h = disp_w / aspect

    img_left = left + (width - disp_w) / 2
    img_top = top + (height - disp_h) / 2
    slide.shapes.add_picture(str(img_path), img_left, img_top, width=disp_w, height=disp_h)


def add_bullet_card(slide, left, top, width, height, title, items, accent_color=ROYAL_BLUE, bg_color=WHITE):
    """Creates a cleanly padded card with a bold heading and structured bullet items."""
    add_card(slide, left, top, width, height, bg_color=bg_color, accent_color=accent_color, accent_side="left")
    tb = slide.shapes.add_textbox(left + Inches(0.22), top + Inches(0.14), width - Inches(0.36), height - Inches(0.26))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT_MAIN
    p0.font.size = Pt(14.5)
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
            r1.font.size = Pt(11.5)
            r1.font.bold = True
            r1.font.color.rgb = accent_color

            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(11.5)
            r2.font.color.rgb = DARK_TEXT
        else:
            r = p.add_run()
            r.text = f"• {item}"
            r.font.name = FONT_MAIN
            r.font.size = Pt(11.5)
            r.font.color.rgb = DARK_TEXT


def style_table_cell(cell, text, font_size=10.5, bold=False, color=DARK_TEXT, bg_color=None, align=PP_ALIGN.CENTER):
    if bg_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.05)
    cell.margin_bottom = Inches(0.05)
    p = cell.text_frame.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = FONT_MAIN
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color


def set_speaker_notes(slide, notes_text):
    slide.notes_slide.notes_text_frame.text = notes_text.strip()


# ----------------------------------------------------------------------
# SLIDES 1 - 14
# ----------------------------------------------------------------------

def build_slide_1_title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, NAVY)

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(0.95), Inches(4.5), Inches(0.38))
    pill.adjustments[0] = 0.5
    pill.fill.solid()
    pill.fill.fore_color.rgb = NAVY_MID
    pill.line.color.rgb = ROYAL_BLUE
    p_pill = pill.text_frame.paragraphs[0]
    p_pill.text = "PHASE 1 PROJECT EVALUATION & DEFENSE"
    p_pill.alignment = PP_ALIGN.CENTER
    p_pill.font.name = FONT_MAIN
    p_pill.font.size = Pt(11)
    p_pill.font.bold = True
    p_pill.font.color.rgb = SKY_BLUE

    tb_t = slide.shapes.add_textbox(Inches(0.9), Inches(1.55), Inches(11.5), Inches(1.9))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p = tf_t.paragraphs[0]
    p.text = "Robustness of Audio Deepfake Detection Against\nBackground-Noise Masking & Room Reverberation"
    p.font.name = FONT_MAIN
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.line_spacing = 1.15

    tb_s = slide.shapes.add_textbox(Inches(0.9), Inches(3.55), Inches(11.5), Inches(0.8))
    tf_s = tb_s.text_frame
    tf_s.word_wrap = True
    p_s = tf_s.paragraphs[0]
    p_s.text = "Empirical Analysis of Acoustic Laundering Attacks, the Speech Enhancement Distortion Paradox, and Multi-Condition Graph Attention Defense"
    p_s.font.name = FONT_MAIN
    p_s.font.size = Pt(16.5)
    p_s.font.color.rgb = RGBColor(203, 213, 225)

    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(4.55), Inches(11.5), Inches(0.03))
    div.fill.solid()
    div.fill.fore_color.rgb = ROYAL_BLUE
    div.line.fill.background()

    specs = [
        ("ARCHITECTURE", "AASIST Graph Attention\n(Model A vs. Model B)", SKY_BLUE),
        ("CORPORA & NOISE", "ASVspoof 2019 LA + MS-SNSD\n+ OpenSLR RIRS_NOISES", RGBColor(167, 243, 208)),
        ("SPEECH ENHANCERS", "MetricGAN+ & SepFormer\n(30,000+ Test Utterances)", RGBColor(253, 230, 138)),
        ("PHASE 1 STATUS", "100% Matrix Complete\n(n=3 Seeds, 100 Epochs)", RGBColor(196, 181, 253)),
    ]
    for i, (lbl, val, col) in enumerate(specs):
        left = Inches(0.9 + i * 2.95)
        add_card(slide, left, Inches(4.9), Inches(2.72), Inches(1.55),
                 bg_color=NAVY_MID, border_color=RGBColor(51, 78, 128), accent_color=col, accent_side="top")
        tb = slide.shapes.add_textbox(left + Inches(0.18), Inches(5.08), Inches(2.36), Inches(1.25))
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = lbl
        p1.font.name = FONT_MAIN
        p1.font.size = Pt(10)
        p1.font.bold = True
        p1.font.color.rgb = col
        p1.space_after = Pt(6)

        p2 = tf.add_paragraph()
        p2.text = val
        p2.font.name = FONT_MAIN
        p2.font.size = Pt(12.5)
        p2.font.bold = True
        p2.font.color.rgb = WHITE
        p2.line_spacing = 1.2

    set_speaker_notes(slide,
        "Good morning/afternoon respected panel members. Today we present our Phase 1 evaluation on the "
        "'Robustness of Audio Deepfake Detection Against Background-Noise Masking and Room Reverberation'. "
        "Using the state-of-the-art AASIST architecture, ASVspoof 2019 LA, MS-SNSD noise, and OpenSLR room impulse responses, "
        "we investigated how real-world noise defeats deepfake detectors and uncovered the Speech Enhancement Distortion Paradox."
    )


def build_slide_2_executive_kpi(prs):
    slide = create_base_slide(prs, 2, "Executive Summary: Key Findings at a Glance", "PROJECT OVERVIEW & IMPACT")

    kpis = [
        ("0.83%", "Clean Baseline EER", "Model A on pristine studio audio", ROYAL_BLUE),
        ("49.22%", "0 dB Noise Collapse", "Model A degrades to coin-toss guessing", RED),
        ("22.05%", "Best Defense EER", "Model B (n=3) + MetricGAN+ average", GREEN),
        ("35.4%", "Relative Error Cut", "Improvement over noisy Model A (34.11%)", GOLD),
    ]
    for i, (num, title, sub, col) in enumerate(kpis):
        left = Inches(0.65 + i * 3.08)
        add_card(slide, left, Inches(1.38), Inches(2.83), Inches(1.65), bg_color=WHITE, accent_color=col, accent_side="top")
        tb = slide.shapes.add_textbox(left + Inches(0.18), Inches(1.52), Inches(2.47), Inches(1.4))
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = num
        p1.font.name = FONT_MAIN
        p1.font.size = Pt(30)
        p1.font.bold = True
        p1.font.color.rgb = col
        p1.space_after = Pt(2)

        p2 = tf.add_paragraph()
        p2.text = title
        p2.font.name = FONT_MAIN
        p2.font.size = Pt(13)
        p2.font.bold = True
        p2.font.color.rgb = NAVY
        p2.space_after = Pt(2)

        p3 = tf.add_paragraph()
        p3.text = sub
        p3.font.name = FONT_MAIN
        p3.font.size = Pt(10.5)
        p3.font.color.rgb = MUTED_TEXT

    pillars = [
        ("1. The Vulnerability", RED, [
            ("Studio Blindspot", "SOTA countermeasures overfit to clean micro-artifacts."),
            ("Acoustic Laundering", "Adding background noise (traffic, cafe, HVAC) masks synthetic cues."),
            ("Result", "Baseline error jumps 40x—from 0.83% to 34.11% avg (49.22% at 0 dB).")
        ]),
        ("2. The Scientific Discovery", GOLD, [
            ("Naive Assumption Tested", "Applied MetricGAN+ & SepFormer to clean noisy speech."),
            ("Enhancement Paradox", "Error stayed at 27.52% (SepFormer) & 39.73% (MetricGAN+)."),
            ("Root Cause", "Speech enhancers distort phase cues, mimicking spoofing artifacts.")
        ]),
        ("3. Our Phase 1 Defense", GREEN, [
            ("Multi-Condition Training", "Retrained AASIST with +30% MS-SNSD noise & simulated RIRs."),
            ("Training Rigor", "100 epochs, Focal Loss (γ=2), SWA, verified across 3 seeds."),
            ("Synergistic Gain", "Model B + MetricGAN+ restores error down to 22.05% EER.")
        ]),
    ]
    for i, (title, col, bullets) in enumerate(pillars):
        left = Inches(0.65 + i * 4.1)
        add_bullet_card(slide, left, Inches(3.25), Inches(3.85), Inches(3.6), title, bullets, accent_color=col, bg_color=WHITE)

    set_speaker_notes(slide,
        "Before diving into the technical details, here is our Phase 1 executive summary. "
        "Our clean baseline achieves 0.83% EER, but under 0 dB background noise it collapses to 49.22%—random guessing. "
        "We discovered that naive speech enhancement fails to fix this, leaving a ~27% error gap. "
        "Our multi-condition Model B combined with MetricGAN+ restores detection to 22.05% EER—a 35.4% relative error reduction."
    )


def build_slide_3_problem(prs):
    slide = create_base_slide(prs, 3, "Problem Statement: Acoustic Laundering & Noise Cliff", "THREAT MODEL & BASELINE FAILURE")

    add_bullet_card(
        slide, Inches(0.65), Inches(1.38), Inches(5.3), Inches(2.65),
        "Why Clean Audio Benchmarks Mislead",
        [
            ("High Lab Accuracy", "Pretrained AASIST achieves 0.83% EER on pristine ASVspoof 2019 LA."),
            ("Deployment Reality", "Real-world voice authentication & scam calls happen over noisy phone lines, street traffic, and reverberant rooms."),
            ("Overfitting Risk", "Clean-trained GNNs rely on fragile high-frequency sub-band cues that vanish under noise.")
        ],
        accent_color=NAVY
    )

    add_bullet_card(
        slide, Inches(0.65), Inches(4.22), Inches(5.3), Inches(2.65),
        "The Acoustic Laundering Threat",
        [
            ("Adversarial Masking", "Attackers intentionally add ambient noise or room echo to 'launder' AI-cloned speech."),
            ("0 dB Catastrophe", "At 0 dB SNR (noise power = speech power), Model A error hits 49.22% (coin flip)."),
            ("Urgency", "Even mild 20 dB noise increases baseline error by 28x (0.78% → 21.90%).")
        ],
        accent_color=RED, bg_color=RED_BG
    )

    add_framed_chart(slide, "02_noise_level_cliff.png", Inches(6.18), Inches(1.38), Inches(6.5), Inches(5.49))

    set_speaker_notes(slide,
        "Slide 3 illustrates the acoustic laundering threat. While Model A achieves 0.78% EER on clean speech, "
        "adding even light 20 dB noise jumps the error to 21.9%. At 0 dB—equivalent to a noisy street or cafe—"
        "the baseline detector collapses completely to 49.22% error, which is mathematically equivalent to random guessing."
    )


def build_slide_4_methodology_architecture(prs):
    slide = create_base_slide(prs, 4, "Experimental Methodology & Two-Branch Pipeline", "SYSTEM ARCHITECTURE & CORPORA")

    add_card(slide, Inches(0.65), Inches(1.35), Inches(12.03), Inches(1.25), bg_color=WHITE, accent_color=NAVY, accent_side="left")
    tb_c = slide.shapes.add_textbox(Inches(0.88), Inches(1.45), Inches(11.6), Inches(1.05))
    tf_c = tb_c.text_frame
    tf_c.word_wrap = True
    p0 = tf_c.paragraphs[0]
    p0.text = "Corpora & Experimental Matrix (100% Completed)"
    p0.font.name = FONT_MAIN
    p0.font.size = Pt(13.5)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(4)

    p1 = tf_c.add_paragraph()
    p1.text = "• Speech Corpus: ASVspoof 2019 Logical Access (LA) — Train: 25,380 | Dev: 24,844 | Eval: 71,237 (10k balanced subset, 13 attack types A07–A19)"
    p1.font.name = FONT_MAIN
    p1.font.size = Pt(11)
    p1.font.color.rgb = DARK_TEXT
    p1.space_after = Pt(3)

    p2 = tf_c.add_paragraph()
    p2.text = "• Degradation & Enhancement: MS-SNSD Noise + OpenSLR RIRS_NOISES at {0, 10, 20} dB SNR  |  SpeechBrain MetricGAN+ & SepFormer (30,000+ test clips)"
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(11)
    p2.font.color.rgb = DARK_TEXT

    add_card(slide, Inches(0.65), Inches(2.8), Inches(12.03), Inches(1.85), bg_color=WHITE, accent_color=RED, accent_side="left")
    tb_ba = slide.shapes.add_textbox(Inches(0.88), Inches(2.9), Inches(11.6), Inches(0.32))
    p_ba = tb_ba.text_frame.paragraphs[0]
    p_ba.text = "BRANCH 1 — Baseline Paradigm (Model A: Pretrained Clean AASIST)"
    p_ba.font.name = FONT_MAIN
    p_ba.font.size = Pt(12.5)
    p_ba.font.bold = True
    p_ba.font.color.rgb = RED

    boxes_a = [
        ("ASVspoof 2019 Eval\n(Clean Speech)", NAVY_MID),
        ("Acoustic Laundering\n(0, 10, 20 dB Noise)", RED),
        ("Test-Time SE\n(MetricGAN+ / SepFormer)", GOLD),
        ("Pretrained Model A\n(Clean AASIST Weights)", DARK_TEXT),
        ("Outcome: Fails\n(34.11% Noisy / 27.5% SE)", RED),
    ]
    for i, (txt, col) in enumerate(boxes_a):
        bx = Inches(0.9 + i * 2.38)
        sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, bx, Inches(3.35), Inches(2.05), Inches(1.05))
        sh.adjustments[0] = 0.08
        sh.fill.solid()
        sh.fill.fore_color.rgb = col
        sh.line.fill.background()
        p = sh.text_frame.paragraphs[0]
        p.text = txt
        p.alignment = PP_ALIGN.CENTER
        p.font.name = FONT_MAIN
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = WHITE
        if i < 4:
            arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, bx + Inches(2.1), Inches(3.75), Inches(0.23), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED_TEXT
            arr.line.fill.background()

    add_card(slide, Inches(0.65), Inches(4.85), Inches(12.03), Inches(2.0), bg_color=GREEN_BG, border_color=GREEN, accent_color=GREEN, accent_side="left")
    tb_bb = slide.shapes.add_textbox(Inches(0.88), Inches(4.95), Inches(11.6), Inches(0.32))
    p_bb = tb_bb.text_frame.paragraphs[0]
    p_bb.text = "BRANCH 2 — Our Proposed Defense (Model B: Multi-Condition Noise + RIR Augmentation, n=3 Seeds)"
    p_bb.font.name = FONT_MAIN
    p_bb.font.size = Pt(12.5)
    p_bb.font.bold = True
    p_bb.font.color.rgb = GREEN

    boxes_b = [
        ("ASVspoof Train\n+ 30% MS-SNSD & RIRs", NAVY_MID),
        ("AASIST Training\n(Focal Loss γ=2, 100 Ep)", ROYAL_BLUE),
        ("SWA & Selection\n(Dev EER 0.787% @ Ep66)", ROYAL_BLUE),
        ("Synergistic Eval\n(Model B + MetricGAN+)", GREEN),
        ("Best Defense: 22.05%\n(35.4% Relative Cut)", GREEN),
    ]
    for i, (txt, col) in enumerate(boxes_b):
        bx = Inches(0.9 + i * 2.38)
        sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, bx, Inches(5.42), Inches(2.05), Inches(1.15))
        sh.adjustments[0] = 0.08
        sh.fill.solid()
        sh.fill.fore_color.rgb = col
        sh.line.fill.background()
        p = sh.text_frame.paragraphs[0]
        p.text = txt
        p.alignment = PP_ALIGN.CENTER
        p.font.name = FONT_MAIN
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = WHITE
        if i < 4:
            arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, bx + Inches(2.1), Inches(5.87), Inches(0.23), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = GREEN
            arr.line.fill.background()

    set_speaker_notes(slide,
        "Slide 4 details our experimental methodology. We used ASVspoof 2019 Logical Access paired with MS-SNSD noise "
        "and OpenSLR simulated room impulse responses. In Branch 1, we benchmarked the clean pretrained AASIST baseline "
        "with and without MetricGAN+ and SepFormer speech enhancers. In Branch 2, we trained Model B with 30% multi-condition "
        "noise and reverberation augmentation across 3 independent random seeds using Focal Loss and SWA."
    )


def build_slide_5_paradox(prs):
    slide = create_base_slide(prs, 5, "Core Scientific Discovery: The Enhancement Distortion Paradox", "NOVEL DIAGNOSTIC FINDING")

    add_framed_chart(slide, "03_enhancement_paradox.png", Inches(0.65), Inches(1.38), Inches(6.45), Inches(5.49))

    add_bullet_card(
        slide, Inches(7.32), Inches(1.38), Inches(5.36), Inches(5.49),
        "Why Noise-Removal AI Fails Forensics",
        [
            ("Naive Engineering Hypothesis", "Running an AI denoiser (SepFormer / MetricGAN+) before AASIST should strip noise and restore 0.83% clean accuracy."),
            ("Empirical Refutation", "On 0 dB noisy speech, SepFormer still leaves 27.52% EER and MetricGAN+ leaves 39.73% EER—a ~27% unrecovered error gap."),
            ("Perceptual vs. Forensic Mismatch", "Speech enhancers optimize human listening quality (PESQ/MOS), introducing non-linear phase smearing and high-frequency spectral voids."),
            ("Out-of-Distribution Trigger", "AASIST's graph attention heads mistake these neural denoiser artifacts for vocoder synthesis cues, triggering false alarms on real humans.")
        ],
        accent_color=GOLD, bg_color=GOLD_BG
    )

    set_speaker_notes(slide,
        "This slide presents our core scientific contribution: the Speech Enhancement Distortion Paradox. "
        "Intuitively, removing background noise with SepFormer should restore clean 0.8% accuracy. In reality, "
        "it leaves a 27.5% error gap. Speech enhancers optimize for human ears, not forensic authenticity—their "
        "phase smearing and spectral voids mimic deepfake artifacts to the detector."
    )


def build_slide_6_main_benchmark(prs):
    slide = create_base_slide(prs, 6, "Primary Benchmark: Model A vs. Multi-Condition Model B", "MAIN EXPERIMENTAL RESULTS")

    add_framed_chart(slide, "01_main_benchmark.png", Inches(0.65), Inches(1.38), Inches(6.15), Inches(5.49))

    table_shape = slide.shapes.add_table(5, 5, Inches(7.0), Inches(1.38), Inches(5.68), Inches(2.95))
    table = table_shape.table
    widths = [Inches(1.88), Inches(0.85), Inches(0.98), Inches(0.99), Inches(0.98)]
    for idx, w in enumerate(widths):
        table.columns[idx].width = w

    headers = ["Model", "Clean", "Noisy (Avg)", "MetricGAN+", "SepFormer"]
    rows = [
        ["Model A (Clean Baseline)", "0.83%", "34.11%", "29.17%", "23.25%"],
        ["Model B (Seed 123)", "3.75%", "17.06%", "19.34%", "19.78%"],
        ["Model B (Seed 2024)", "22.18%", "36.84%", "25.50%", "33.47%"],
        ["Model B (n=3 Mean ± SD)", "12.93 ± 9.22%", "26.73 ± 9.90%", "22.05 ± 3.14%", "26.45 ± 6.85%"],
    ]

    for c, h in enumerate(headers):
        style_table_cell(table.cell(0, c), h, font_size=10.5, bold=True, color=WHITE, bg_color=NAVY)

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            bg = GREEN_BG if r_idx == 3 else (ROW_ALT if r_idx % 2 == 1 else WHITE)
            fg = DARK_TEXT
            bld = False
            if r_idx == 0 and c_idx == 2:
                fg, bld = RED, True
            elif r_idx == 3 and c_idx == 3:
                fg, bld = GREEN, True
            elif r_idx == 3 and c_idx == 0:
                bld = True
            align = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            style_table_cell(table.cell(r_idx + 1, c_idx), val, font_size=9.5, bold=bld, color=fg, bg_color=bg, align=align)

    add_bullet_card(
        slide, Inches(7.0), Inches(4.52), Inches(5.68), Inches(2.35),
        "Key Benchmark Conclusions",
        [
            ("Best Overall System", "Model B + MetricGAN+ achieves 22.05% ± 3.14% EER (35.4% relative error reduction vs. Model A noisy 34.11%)."),
            ("Low Variance Under SE", "MetricGAN+ stabilizes Model B across seeds (±3.14% SD vs. ±9.90% raw noisy)."),
            ("Clean-Robustness Trade-off", "Model B clean EER rises to 12.93%—a key target for Phase 2 joint optimization.")
        ],
        accent_color=GREEN
    )

    set_speaker_notes(slide,
        "Here is our primary benchmark table alongside the visual comparison. Under average noise, Model A fails at 34.11%. "
        "Our noise-augmented Model B drops raw noisy error to 26.73%, and when paired with MetricGAN+ achieves our best "
        "overall defense at 22.05% EER with tight cross-seed variance of ±3.14%."
    )


def build_slide_7_per_snr(prs):
    slide = create_base_slide(prs, 7, "Per-SNR Performance: Clean, 0 dB, 10 dB, and 20 dB", "GRANULAR NOISE INTENSITY ANALYSIS")

    table_shape = slide.shapes.add_table(7, 6, Inches(0.65), Inches(1.38), Inches(7.55), Inches(5.49))
    table = table_shape.table
    widths = [Inches(1.85), Inches(1.10), Inches(1.15), Inches(1.15), Inches(1.15), Inches(1.15)]
    for idx, w in enumerate(widths):
        table.columns[idx].width = w

    headers = ["Model", "Processing", "Clean Subset", "0 dB (Heavy)", "10 dB (Med)", "20 dB (Light)"]
    rows = [
        ["Model A (Clean)", "Noisy", "0.78%", "49.22%", "31.20%", "21.90%"],
        ["Model A (Clean)", "MetricGAN+", "0.78%", "39.73%", "25.78%", "22.00%"],
        ["Model A (Clean)", "SepFormer", "0.78%", "27.52%", "22.75%", "19.48%"],
        ["Model B (n=3)", "Noisy", "13.31 ± 9.28%", "36.34 ± 10.36%", "24.41 ± 9.97%", "19.44 ± 9.38%"],
        ["Model B (n=3)", "MetricGAN+", "13.31 ± 9.28%", "28.00 ± 2.15%", "20.20 ± 3.30%", "17.95 ± 4.42%"],
        ["Model B (n=3)", "SepFormer", "13.31 ± 9.28%", "29.52 ± 4.90%", "25.62 ± 7.27%", "24.22 ± 8.39%"],
    ]

    for c, h in enumerate(headers):
        style_table_cell(table.cell(0, c), h, font_size=10.5, bold=True, color=WHITE, bg_color=NAVY)

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            bg = GREEN_BG if r_idx == 4 else (ROW_ALT if r_idx % 2 == 1 else WHITE)
            fg = DARK_TEXT
            bld = False
            if r_idx == 0 and c_idx == 3:
                fg, bld = RED, True
            elif r_idx == 4 and c_idx >= 3:
                fg, bld = GREEN, True
            elif r_idx == 4 and c_idx <= 1:
                bld = True
            align = PP_ALIGN.LEFT if c_idx <= 1 else PP_ALIGN.CENTER
            style_table_cell(table.cell(r_idx + 1, c_idx), val, font_size=9.5, bold=bld, color=fg, bg_color=bg, align=align)

    add_bullet_card(
        slide, Inches(8.42), Inches(1.38), Inches(4.26), Inches(5.49),
        "SNR-by-SNR Insights",
        [
            ("0 dB (Extreme Noise)", "Model A collapses to 49.22%. Model B + MetricGAN+ cuts error to 28.00% ± 2.15%—a 21.2-point absolute gain."),
            ("10 dB (Urban/Cafe)", "Model A suffers 31.20% EER. Our defense lowers this to 20.20% ± 3.30%."),
            ("20 dB (Mild Ambient)", "Model B + MetricGAN+ reaches 17.95% EER, outperforming all Model A variants."),
            ("Enhancer Synergy", "Model B pairs far better with MetricGAN+ (22.05% avg) than SepFormer (26.45% avg) because MetricGAN+ distortions are smoother.")
        ],
        accent_color=ROYAL_BLUE
    )

    set_speaker_notes(slide,
        "Slide 7 breaks down our 10,000-file evaluation subset across 0, 10, and 20 dB SNR. "
        "At 0 dB, Model B plus MetricGAN+ cuts error from 49.22% down to 28.00% with only ±2.15% variance. "
        "Notice also that Model B works significantly better with MetricGAN+ than SepFormer across every noise level."
    )


def build_slide_8_attack_dissection(prs):
    slide = create_base_slide(prs, 8, "Attack Dissection: Neural Vocoders vs. Vocoder-Free", "PER-ATTACK VULNERABILITY (A07–A19)")

    add_framed_chart(slide, "04_attack_types.png", Inches(0.65), Inches(1.38), Inches(6.25), Inches(5.49))

    table_shape = slide.shapes.add_table(7, 5, Inches(7.1), Inches(1.38), Inches(5.58), Inches(3.45))
    table = table_shape.table
    widths = [Inches(0.75), Inches(1.88), Inches(0.85), Inches(0.95), Inches(1.15)]
    for idx, w in enumerate(widths):
        table.columns[idx].width = w

    headers = ["ID", "Attack Mechanism", "A Clean", "A Noisy", "B + MetricGAN+"]
    rows = [
        ["A09", "Vocoder-Free (Spectral)", "0.00%", "28.86%", "8.74 ± 1.89%"],
        ["A11", "Griffin-Lim Phase Est.", "0.17%", "34.36%", "11.01 ± 2.61%"],
        ["A13", "CycleGAN Voice Conv.", "0.17%", "35.60%", "11.69 ± 3.90%"],
        ["A17", "Neural Waveform Filter", "1.28%", "29.52%", "38.39 ± 5.80%"],
        ["A18", "Tacotron 2 + WaveRNN", "2.90%", "32.50%", "41.84 ± 4.85%"],
        ["A19", "WaveGlow Neural Voc.", "0.46%", "28.59%", "37.06 ± 8.67%"],
    ]

    for c, h in enumerate(headers):
        style_table_cell(table.cell(0, c), h, font_size=10, bold=True, color=WHITE, bg_color=NAVY)

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            bg = RED_BG if r_idx >= 3 else (GREEN_BG if r_idx <= 2 else WHITE)
            fg = DARK_TEXT
            bld = False
            if c_idx == 4:
                fg = RED if r_idx >= 3 else GREEN
                bld = True
            align = PP_ALIGN.LEFT if c_idx == 1 else PP_ALIGN.CENTER
            style_table_cell(table.cell(r_idx + 1, c_idx), val, font_size=9.5, bold=bld, color=fg, bg_color=bg, align=align)

    add_bullet_card(
        slide, Inches(7.1), Inches(5.02), Inches(5.58), Inches(1.85),
        "Physical Acoustic Explanation",
        [
            ("Vocoder-Free (A09–A13)", "Coarse spectral envelope flaws survive noise, keeping B + MetricGAN+ error low (8.7%–11.7%)."),
            ("Neural Vocoders (A17–A19)", "Rely on microscopic sub-band phase cues. Noise & denoising erase these cues, leaving 37%–42% EER.")
        ],
        accent_color=RED, bg_color=RED_BG
    )

    set_speaker_notes(slide,
        "Dissecting all 13 ASVspoof 2019 attacks revealed a sharp divide. Vocoder-free attacks like A09 and A11, "
        "and voice conversion like A13, remain highly detectable at 8.7% to 11.7% error. In contrast, modern neural "
        "vocoders like WaveRNN (A18) and WaveGlow (A19) suffer ~40% error because noise masks their micro-phase cues."
    )


def build_slide_9_training_loss(prs):
    slide = create_base_slide(prs, 9, "Model B Training Dynamics: 100-Epoch Focal Loss", "DEEP LEARNING CONVERGENCE")

    add_framed_chart(slide, "05_ml_training_loss.png", Inches(0.65), Inches(1.38), Inches(6.55), Inches(5.49))

    add_bullet_card(
        slide, Inches(7.42), Inches(1.38), Inches(5.26), Inches(5.49),
        "Real Training Log Verification (Seed 123)",
        [
            ("Focal Loss (γ = 2.0)", "Down-weights easy clean utterances so gradients focus on hard, noise-corrupted boundary trials."),
            ("Monotonic Convergence", "Logged Focal Loss drops smoothly from 0.01795 (Epoch 0) to 0.00025 (Epoch 99) with zero divergence."),
            ("SWA Stabilization (Ep 80–99)", "Stochastic Weight Averaging averages late checkpoints to settle into flat, wide loss minima for noise robustness."),
            ("Multi-Seed Reproducibility", "Trained identically across 3 independent random seeds (42, 123, 2024) to report honest mean ± SD.")
        ],
        accent_color=ROYAL_BLUE
    )

    set_speaker_notes(slide,
        "Slide 9 shows the real 100-epoch training curve from our Model B Seed 123 log. Using Focal Loss with gamma=2.0, "
        "training loss drops smoothly from 0.01795 down to 0.00025 without any gradient spikes. In epochs 80 to 99, "
        "we apply Stochastic Weight Averaging to find flatter minima that generalize better to unseen acoustic conditions."
    )


def build_slide_10_validation_leakage(prs):
    slide = create_base_slide(prs, 10, "Generalization Proof & Zero Test-Data Leakage", "VALIDATION & MODEL SELECTION")

    add_framed_chart(slide, "06_ml_validation_eer.png", Inches(0.65), Inches(1.35), Inches(5.9), Inches(3.65))
    add_framed_chart(slide, "07_ml_loss_and_val.png", Inches(6.78), Inches(1.35), Inches(5.9), Inches(3.65))

    add_bullet_card(
        slide, Inches(0.65), Inches(5.18), Inches(12.03), Inches(1.72),
        "Strict ML Evaluation Hygiene",
        [
            ("Zero Test-Set Leakage", "Checkpoint selection was performed strictly on the 24,844-file ASVspoof Dev set; best checkpoint hit 0.787% Dev EER at Epoch 66."),
            ("No Overfitting Signature", "Dual-axis tracking proves training loss and Dev EER descend in lockstep through 100 epochs without validation divergence.")
        ],
        accent_color=GREEN, bg_color=GREEN_BG
    )

    set_speaker_notes(slide,
        "To guarantee academic integrity, we enforced strict partition separation. Model selection was done solely "
        "on the 24,844-utterance Development set, reaching 0.787% Dev EER at Epoch 66. The dual-axis plot confirms "
        "that training loss and validation error decrease together with zero overfitting."
    )


def build_slide_11_confusion_roc(prs):
    slide = create_base_slide(prs, 11, "Statistical Discrimination: Confusion Matrix & ROC AUC", "CLASSIFICATION DIAGNOSTICS")

    add_framed_chart(slide, "08_ml_confusion_matrix.png", Inches(0.65), Inches(1.35), Inches(5.9), Inches(3.65))
    add_framed_chart(slide, "09_roc_curve.png", Inches(6.78), Inches(1.35), Inches(5.9), Inches(3.65))

    add_bullet_card(
        slide, Inches(0.65), Inches(5.18), Inches(12.03), Inches(1.72),
        "Threshold & Discrimination Recovery at 0 dB EER Operating Point",
        [
            ("Confusion Matrix Recovery", "At 0 dB EER threshold (FAR = FRR = EER), baseline collapses to 50.8% (coin flip), while our defense restores 72.0% balanced accuracy."),
            ("ROC AUC Restoration", "Area Under Curve recovers from 0.510 (chance diagonal) under heavy noise to 0.810 with our multi-condition + enhancement pipeline.")
        ],
        accent_color=ROYAL_BLUE
    )

    set_speaker_notes(slide,
        "At the standard Equal Error Rate operating point under 0 dB noise, the baseline confusion matrix collapses to "
        "50.8% accuracy—random guessing—with an ROC AUC of 0.510. Our defense restores balanced accuracy to 72.0% and "
        "lifts the ROC AUC back to 0.810."
    )


def build_slide_12_optimization_hardware(prs):
    slide = create_base_slide(prs, 12, "Optimization Schedule, Hyperparameters & GPU Efficiency", "ENGINEERING RIGOR")

    add_framed_chart(slide, "11_learning_rate_schedule.png", Inches(0.65), Inches(1.35), Inches(5.9), Inches(3.25))
    add_framed_chart(slide, "10_gpu_runtime.png", Inches(6.78), Inches(1.35), Inches(5.9), Inches(3.25))

    table_shape = slide.shapes.add_table(4, 4, Inches(0.65), Inches(4.78), Inches(12.03), Inches(2.12))
    table = table_shape.table
    widths = [Inches(2.3), Inches(3.715), Inches(2.3), Inches(3.715)]
    for idx, w in enumerate(widths):
        table.columns[idx].width = w

    pairs = [
        ("Architecture", "AASIST (Spectro-Temporal GNN)", "Batch Size & Epochs", "Batch 64  |  100 Epochs (10.4 min/ep, 17.2 h)"),
        ("Optimizer & LR", "Adam (1e-4 → 1e-6 Cosine) + SWA (1e-5)", "Precision & VRAM", "FP16 AMP — 4.5 GB VRAM (69% saved vs 14.6 GB)"),
        ("Loss Function", "Focal Loss (γ = 2.0, α = 0.5)", "Compute Hardware", "Single NVIDIA Tesla T4 GPU (Google Colab)"),
        ("Augmentation", "+30% MS-SNSD Noise & OpenSLR RIRs", "Reproducibility", "3 Independent Seeds (42, 123, 2024)"),
    ]
    for r_idx, (k1, v1, k2, v2) in enumerate(pairs):
        bg = ROW_ALT if r_idx % 2 == 1 else WHITE
        style_table_cell(table.cell(r_idx, 0), k1, font_size=10, bold=True, color=NAVY, bg_color=bg, align=PP_ALIGN.LEFT)
        style_table_cell(table.cell(r_idx, 1), v1, font_size=10, bold=False, color=DARK_TEXT, bg_color=bg, align=PP_ALIGN.LEFT)
        style_table_cell(table.cell(r_idx, 2), k2, font_size=10, bold=True, color=NAVY, bg_color=bg, align=PP_ALIGN.LEFT)
        style_table_cell(table.cell(r_idx, 3), v2, font_size=10, bold=("69%" in v2), color=(GREEN if "69%" in v2 else DARK_TEXT), bg_color=bg, align=PP_ALIGN.LEFT)

    set_speaker_notes(slide,
        "From an engineering standpoint, we used Cosine Annealing from 1e-4 down to 1e-6 followed by SWA at 1e-5. "
        "By enabling PyTorch FP16 Automatic Mixed Precision, we cut GPU VRAM from 14.6 GB down to 4.5 GB—a 69% savings—"
        "allowing full batch-size-64 training on a single NVIDIA T4 GPU in 10.4 minutes per epoch."
    )


def build_slide_13_milestones_roadmap(prs):
    slide = create_base_slide(prs, 13, "Phase 1 Milestones Completed & Phase 2 Roadmap", "PROJECT STATUS & NEXT STEPS")

    add_bullet_card(
        slide, Inches(0.65), Inches(1.38), Inches(5.85), Inches(5.49),
        "Phase 1 Completed Deliverables (100%)",
        [
            ("Laundering Benchmark Built", "Synthesized & evaluated 30,000+ noisy and enhanced utterances across 0, 10, 20 dB SNR."),
            ("Baseline Collapse Quantified", "Replicated 0.83% clean AASIST and proved 49.22% failure at 0 dB."),
            ("Enhancement Paradox Discovered", "Evaluated MetricGAN+ & SepFormer, uncovering the ~27% artifact gap."),
            ("Multi-Condition Defense Trained", "Trained Model B across 3 seeds (100 epochs each), reaching 22.05% EER."),
            ("Attack Dissection Complete", "Mapped vulnerability across all 13 ASVspoof 2019 attacks (A07–A19).")
        ],
        accent_color=GREEN, bg_color=GREEN_BG
    )

    add_bullet_card(
        slide, Inches(6.83), Inches(1.38), Inches(5.85), Inches(5.49),
        "Phase 2 Research Roadmap (Closing the 22% Gap)",
        [
            ("Joint End-to-End Fine-Tuning", "Connect Speech Enhancer + AASIST into one differentiable pipeline so enhancement preserves forensic phase cues."),
            ("Artifact-Aware Auxiliary Loss", "Penalize the detector for reacting to denoiser smearing & recover Model B's clean accuracy (12.93% → <2%)."),
            ("Cross-Dataset Generalization", "Validate on out-of-domain datasets (ASVspoof 2021, In-The-Wild Audio, WaveFake)."),
            ("Edge & Real-Time Profiling", "INT8 quantization and latency benchmarking for real-time telephony deployment.")
        ],
        accent_color=ROYAL_BLUE, bg_color=WHITE
    )

    set_speaker_notes(slide,
        "In Phase 1, 100% of our experimental matrix is complete. In Phase 2, we will close the remaining 22% error gap "
        "and recover clean-audio precision by jointly fine-tuning the speech enhancer and AASIST end-to-end with an "
        "artifact-aware loss, followed by cross-dataset validation on In-The-Wild deepfakes."
    )


def build_slide_14_conclusion(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, NAVY)

    tb_t = slide.shapes.add_textbox(Inches(0.9), Inches(0.85), Inches(11.5), Inches(1.0))
    p = tb_t.text_frame.paragraphs[0]
    p.text = "Phase 1 Conclusion: Core Contributions"
    p.font.name = FONT_MAIN
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = WHITE

    cards = [
        ("1. Real-World Vulnerability",
         "Proved that acoustic laundering destroys clean-trained SOTA detectors, surging error from 0.83% to 49.22% at 0 dB SNR.",
         RED),
        ("2. Enhancement Paradox",
         "Demonstrated that naive AI noise removal leaves a ~27% error gap because perceptual denoising introduces spoofing-like phase artifacts.",
         GOLD),
        ("3. Multi-Condition Defense",
         "Trained noise-augmented AASIST across 3 seeds and paired with MetricGAN+ to reach 22.05% EER (35.4% relative gain).",
         GREEN),
    ]
    for i, (title, desc, col) in enumerate(cards):
        left = Inches(0.9 + i * 3.95)
        add_card(slide, left, Inches(2.1), Inches(3.65), Inches(3.35),
                 bg_color=NAVY_MID, border_color=col, accent_color=col, accent_side="top")
        tb = slide.shapes.add_textbox(left + Inches(0.22), Inches(2.35), Inches(3.21), Inches(2.9))
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = title
        p1.font.name = FONT_MAIN
        p1.font.size = Pt(16.5)
        p1.font.bold = True
        p1.font.color.rgb = col
        p1.space_after = Pt(12)

        p2 = tf.add_paragraph()
        p2.text = desc
        p2.font.name = FONT_MAIN
        p2.font.size = Pt(12.5)
        p2.font.color.rgb = WHITE
        p2.line_spacing = 1.25

    tb_q = slide.shapes.add_textbox(Inches(0.9), Inches(5.95), Inches(11.5), Inches(0.8))
    pq = tb_q.text_frame.paragraphs[0]
    pq.text = "Thank You!  We Welcome Your Questions & Feedback."
    pq.alignment = PP_ALIGN.CENTER
    pq.font.name = FONT_MAIN
    pq.font.size = Pt(22)
    pq.font.bold = True
    pq.font.color.rgb = SKY_BLUE

    set_speaker_notes(slide,
        "To conclude: we proved that real-world noise collapses clean detectors to random guessing, uncovered why "
        "off-the-shelf speech enhancement cannot fix it alone, and built a multi-condition defense that reduces error "
        "to 22.05%. Thank you, and we are happy to answer your questions."
    )


def main():
    print("=" * 70)
    print("Building Polished Project-Tailored Phase 1 Presentation (14 Slides)...")
    print("=" * 70)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_slide_1_title(prs)
    build_slide_2_executive_kpi(prs)
    build_slide_3_problem(prs)
    build_slide_4_methodology_architecture(prs)
    build_slide_5_paradox(prs)
    build_slide_6_main_benchmark(prs)
    build_slide_7_per_snr(prs)
    build_slide_8_attack_dissection(prs)
    build_slide_9_training_loss(prs)
    build_slide_10_validation_leakage(prs)
    build_slide_11_confusion_roc(prs)
    build_slide_12_optimization_hardware(prs)
    build_slide_13_milestones_roadmap(prs)
    build_slide_14_conclusion(prs)

    targets = [
        ("repo", OUTPUT_REPO),
        ("Downloads", OUTPUT_DOWNLOADS if DOWNLOADS_DIR.exists() else None),
        ("Artifacts", ARTIFACTS_DIR / "Audio_Deepfake_Defense_Phase_1_Presentation.pptx" if ARTIFACTS_DIR.exists() else None),
    ]

    for label, path in targets:
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            prs.save(path)
            print(f"✓ Saved to {label}: {path}")
        except PermissionError:
            alt_path = path.with_name(path.stem + "_v2" + path.suffix)
            prs.save(alt_path)
            print(f"⚠ {path.name} is open in PowerPoint; saved updated deck to {label}: {alt_path}")

    print("=" * 70)
    print("Done! 14 polished widescreen slides generated successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()
