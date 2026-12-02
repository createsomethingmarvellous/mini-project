"""
Populate Fotmat_headerand footer.docx with the complete Phase 1 Project Report
matching every section and subsection in Contents.docx, using 100% verified
project data, tables, citations, and 300-DPI figures.

Preserves the exact A4 page setup, margins, and dynamic institutional footer:
'Department of AI & ML, BGSCET     Page X | Y'
"""

from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

FORMAT_DOCX = Path(r"C:\Users\Anup n raykar\Downloads\Fotmat_headerand footer.docx")
OUT_DOWNLOADS = Path(r"C:\Users\Anup n raykar\Downloads\Phase_1_Project_Report_Filled.docx")
OUT_REPO = Path(r"D:\mini project\mini_project_scaffold\results\Phase_1_Project_Report_Filled.docx")
FIGURES_DIR = Path(r"D:\mini project\mini_project_scaffold\results\figures")

NAVY_HEX = "1B2A4A"
ROW_ALT_HEX = "F1F5F9"
GREEN_BG_HEX = "ECFDF5"
NAVY_RGB = RGBColor(27, 42, 74)
DARK_RGB = RGBColor(30, 41, 59)
MUTED_RGB = RGBColor(100, 116, 139)


def clear_body(doc):
    body = doc._body._body
    for child in list(body):
        if not child.tag.endswith("sectPr"):
            body.remove(child)


def add_p(doc, text="", bold=False, italic=False, size=12, color=DARK_RGB,
          align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=0, space_after=6, line_spacing=1.35):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line_spacing
    if text:
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        r.font.color.rgb = color
    return p


def add_chapter_heading(doc, num_str, title, page_break=True):
    if page_break:
        doc.add_page_break()
    txt = f"CHAPTER {num_str}: {title.upper()}" if num_str else title.upper()
    p = add_p(doc, txt, bold=True, size=15, color=NAVY_RGB,
              align=WD_ALIGN_PARAGRAPH.LEFT, space_before=4, space_after=10, line_spacing=1.2)
    # Subtle bottom border under chapter heading (must appear before spacing/jc in w:pPr)
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="4" w:color="{NAVY_HEX}"/></w:pBdr>')
    pPr.insert(0, pBdr)
    return p


def add_sec_heading(doc, title):
    return add_p(doc, title, bold=True, size=13, color=NAVY_RGB,
                 align=WD_ALIGN_PARAGRAPH.LEFT, space_before=10, space_after=4, line_spacing=1.2)


def add_bullet(doc, lead, body_text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.28)
    p.paragraph_format.first_line_indent = Inches(-0.16)
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25
    r0 = p.add_run("•  ")
    r0.font.name = "Times New Roman"
    r0.font.size = Pt(11.5)
    r0.bold = True
    r0.font.color.rgb = NAVY_RGB
    if lead:
        r1 = p.add_run(lead + ": ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(11.5)
        r1.bold = True
        r1.font.color.rgb = NAVY_RGB
    r2 = p.add_run(body_text)
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(11.5)
    r2.font.color.rgb = DARK_RGB
    return p


def set_cell_shading(cell, fill_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, color_hex="CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'</w:tblBorders>'
    )
    tblLook = tblPr.find(qn("w:tblLook"))
    if tblLook is not None:
        tblLook.addprevious(borders)
    else:
        tblPr.append(borders)


def add_styled_table(doc, headers, rows, caption=None, highlight_last=False, col_widths=None):
    if caption:
        add_p(doc, caption, bold=True, size=10.5, color=NAVY_RGB,
              align=WD_ALIGN_PARAGRAPH.CENTER, space_before=6, space_after=4)
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    set_table_borders(table)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        set_cell_shading(cell, NAVY_HEX)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)
        if col_widths:
            cell.width = Inches(col_widths[c_idx])

    for r_idx, row in enumerate(rows):
        is_last = highlight_last and (r_idx == len(rows) - 1)
        bg = GREEN_BG_HEX if is_last else (ROW_ALT_HEX if r_idx % 2 == 1 else "FFFFFF")
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            set_cell_shading(cell, bg)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(9.5)
            r.bold = is_last or (c_idx == 0)
            r.font.color.rgb = DARK_RGB
            if col_widths:
                cell.width = Inches(col_widths[c_idx])

    add_p(doc, "", space_after=4)
    return table


def add_figure(doc, filename, caption, width_in=6.1):
    img_path = FIGURES_DIR / filename
    if not img_path.exists():
        add_p(doc, f"[Missing figure: {filename}]", italic=True, color=MUTED_RGB)
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    add_p(doc, caption, bold=True, italic=True, size=10, color=NAVY_RGB,
          align=WD_ALIGN_PARAGRAPH.CENTER, space_before=0, space_after=8)


def create_clean_document():
    """Creates a clean A4 document matching Fotmat_headerand footer.docx's exact
    margins, font, and 'Department of AI & ML, BGSCET     Page X | Y' footer,
    without the corrupted 12KB binary blob in the original footer1.xml."""
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.left_margin = Inches(0.98)
    sec.right_margin = Inches(0.59)
    sec.top_margin = Inches(0.59)
    sec.bottom_margin = Inches(0.59)

    # Set default Normal font to Times New Roman 12pt
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    # Build clean institutional footer with dynamic PAGE and NUMPAGES fields
    ftr = sec.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    # Add right-aligned tab stop at printable width (8.27 - 0.98 - 0.59 = 6.70 in)
    from docx.enum.text import WD_TAB_ALIGNMENT
    fp.paragraph_format.tab_stops.add_tab_stop(Inches(6.70), WD_TAB_ALIGNMENT.RIGHT)

    def add_f_run(txt, bold=False):
        r = fp.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.bold = bold
        return r

    def add_field(field_name):
        r = fp.add_run()
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
        instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls('w'), field_name))
        fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
        fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
        r._r.append(fldChar1)
        r._r.append(instrText)
        r._r.append(fldChar2)
        r._r.append(fldChar3)

    add_f_run("Department of AI & ML, BGSCET\tPage ")
    add_field("PAGE")
    add_f_run(" | ")
    add_field("NUMPAGES")
    return doc


def build_report():
    doc = create_clean_document()

    # ==================================================================
    # COVER / TITLE BLOCK
    # ==================================================================
    add_p(doc, "BGS COLLEGE OF ENGINEERING AND TECHNOLOGY", bold=True, size=15, color=NAVY_RGB,
          align=WD_ALIGN_PARAGRAPH.CENTER, space_before=18, space_after=4)
    add_p(doc, "DEPARTMENT OF ARTIFICIAL INTELLIGENCE & MACHINE LEARNING", bold=True, size=12, color=DARK_RGB,
          align=WD_ALIGN_PARAGRAPH.CENTER, space_before=0, space_after=24)
    add_p(doc, "PHASE 1 MINI-PROJECT REPORT", bold=True, size=13, color=MUTED_RGB,
          align=WD_ALIGN_PARAGRAPH.CENTER, space_before=6, space_after=14)
    add_p(doc, "ROBUSTNESS OF AUDIO DEEPFAKE DETECTION AGAINST\nBACKGROUND-NOISE MASKING AND ROOM REVERBERATION",
          bold=True, size=18, color=NAVY_RGB, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=8, space_after=16)
    add_p(doc, "Empirical Investigation of Acoustic Laundering Attacks, the Speech Enhancement Distortion Paradox, and Multi-Condition Graph Attention Defense",
          italic=True, size=12, color=DARK_RGB, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=0, space_after=30)
    add_p(doc, "Submitted in partial fulfillment of the requirements for Phase 1 Project Evaluation\nAcademic Year 2026–2027",
          size=11.5, color=DARK_RGB, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=24, space_after=12)

    # ==================================================================
    # ABSTRACT (i)
    # ==================================================================
    add_chapter_heading(doc, "", "Abstract (i)", page_break=True)
    add_p(doc,
          "Modern audio deepfake countermeasures (CMs) such as AASIST achieve near-perfect accuracy under clean studio "
          "conditions, recording an Equal Error Rate (EER) of 0.83% on the ASVspoof 2019 Logical Access (LA) benchmark. "
          "However, real-world voice authentication and telephony channels expose speech to background noise and room "
          "reverberation, enabling adversaries to perform acoustic laundering attacks that conceal synthetic artifacts.")
    add_p(doc,
          "In Phase 1 of this project, we systematically evaluate two defense paradigms: (1) train-time multi-condition "
          "data augmentation using real-world noise from MS-SNSD and simulated Room Impulse Responses (RIRs) from OpenSLR, "
          "and (2) independent, off-the-shelf test-time speech enhancement (SE) using SpeechBrain MetricGAN+ and SepFormer "
          "across 30,000+ degraded evaluation utterances at 0, 10, and 20 dB Signal-to-Noise Ratio (SNR).")
    add_p(doc,
          "Our experiments demonstrate that baseline pretrained AASIST (Model A) collapses from 0.83% clean EER to 34.11% "
          "average noisy EER and 49.22% EER at 0 dB SNR (equivalent to random guessing). Crucially, we uncover and quantify "
          "the Speech Enhancement Distortion Paradox: applying perceptual denoisers to clean-trained detectors leaves a "
          "persistent ~27% error gap (27.52% for SepFormer and 39.73% for MetricGAN+ at 0 dB) because perceptual smoothing "
          "introduces phase distortions mistaken for spoofing cues. By retraining AASIST with +30% noise and RIR "
          "augmentation using Focal Loss (gamma = 2.0) and Stochastic Weight Averaging (SWA) across three random seeds "
          "(42, 123, 2024), our proposed Model B paired with MetricGAN+ achieves 22.05% ± 3.14% EER across SNRs—a 35.4% "
          "relative error reduction over the noisy baseline.")

    # ==================================================================
    # ACKNOWLEDGMENTS (ii)
    # ==================================================================
    add_chapter_heading(doc, "", "Acknowledgments (ii)", page_break=True)
    add_p(doc,
          "We express our sincere gratitude to the Department of Artificial Intelligence & Machine Learning, BGS College of "
          "Engineering and Technology (BGSCET), for providing the academic framework, guidance, and encouragement required "
          "to complete Phase 1 of this research project.")
    add_p(doc,
          "We thank our project guide and evaluation panel members for their constructive feedback on experimental rigor, "
          "multi-seed statistical validation, and literature positioning. We also acknowledge the open-source research "
          "communities behind ASVspoof 2019, Microsoft MS-SNSD, OpenSLR RIRS_NOISES, AASIST, and SpeechBrain, whose "
          "publicly released benchmarks and pretrained models made reproducible experimentation possible.")

    # ==================================================================
    # TABLE OF CONTENTS / LIST OF FIGURES / LIST OF TABLES (iii, iv)
    # ==================================================================
    add_chapter_heading(doc, "", "Contents", page_break=True)
    toc_rows = [
        ("—", "Abstract / Acknowledgments / List of Figures / List of Tables", "i – iv"),
        ("1", "Introduction (1.1 Topics, 1.2 Motivation, 1.3 Problem Statement, 1.4 Objectives, 1.5 Outline)", "Ch. 1"),
        ("2", "Project Organization (2.1 Software Process Models, 2.2 Roles & Responsibilities)", "Ch. 2"),
        ("3", "Review of Literature (3.1 Introduction, 3.2 Related Works, 3.3 Conclusion of Survey)", "Ch. 3"),
        ("4", "Project Management Plan (4.1 Gantt Chart Schedule, 4.2 Risk Identification)", "Ch. 4"),
        ("5", "Software Requirement Specifications (5.1 Overview to 5.7 Functional Requirements)", "Ch. 5"),
        ("6", "Design (6.1 Architecture, 6.2 GUI/CLI, 6.3 Sequence Diagram, 6.4 Component Design)", "Ch. 6"),
        ("7", "Implementation (7.1 Tools, 7.2 Tech, 7.3 Overview, 7.4 Algorithm, 7.5 Modules)", "Ch. 7"),
        ("8", "Testing (8.1 Introduction, 8.2 Tools & Environment, 8.3 Test Cases)", "Ch. 8"),
        ("9", "Results & Performance Analysis (9.1 Snapshots, 9.2 Tables, 9.3 Analysis)", "Ch. 9"),
        ("10", "Conclusion and Scope for Future Work / Bibliography / Publication Details", "Ch. 10"),
    ]
    add_styled_table(doc, ["Ch.", "Section Title", "Ref"], toc_rows, col_widths=[0.6, 5.2, 0.8])

    add_sec_heading(doc, "List of Figures (iii)")
    lof_rows = [
        ("Fig. 4.1", "Phase 1 Project Schedule (12-Week Gantt Chart)", "Sec. 4.1"),
        ("Fig. 6.1", "System Architecture: Two-Branch Acoustic Laundering Defense Pipeline", "Sec. 6.1"),
        ("Fig. 6.2", "Sequence Diagram: Acoustic Laundering & Multi-Condition Evaluation Flow", "Sec. 6.3"),
        ("Fig. 9.1", "Primary Benchmark: Deepfake Detection Error Rate Under Background Noise", "Sec. 9.1"),
        ("Fig. 9.2", "Noise Level Degradation Cliff Across Clean, 20 dB, 10 dB, and 0 dB SNR", "Sec. 9.1"),
        ("Fig. 9.3", "The Speech Enhancement Paradox: Why Noise Removal Alone Fails", "Sec. 9.1"),
        ("Fig. 9.4", "Vulnerability Dissection by Deepfake Attack Category (Vocoders vs. Vocoder-Free)", "Sec. 9.1"),
        ("Fig. 9.5", "Model B Training Loss Convergence Over 100 Epochs (Focal Loss, Seed 123)", "Sec. 9.1"),
        ("Fig. 9.6", "Model B Development Set Validation EER Trajectory (Best Epoch 66: 0.787%)", "Sec. 9.1"),
        ("Fig. 9.7", "Normalized Confusion Matrices (Baseline 50.8% vs. Proposed Defense 72.0% at 0 dB)", "Sec. 9.1"),
        ("Fig. 9.8", "Receiver Operating Characteristic (ROC) Curve & AUC Recovery (0.510 to 0.810)", "Sec. 9.1"),
        ("Fig. 9.9", "GPU Runtime & FP16 Automatic Mixed Precision Memory Optimization (69% Saved)", "Sec. 9.1"),
    ]
    add_styled_table(doc, ["Fig. No.", "Figure Caption", "Section"], lof_rows, col_widths=[0.9, 4.9, 0.8])

    add_sec_heading(doc, "List of Tables (iv)")
    lot_rows = [
        ("Table 2.1", "Team Roles and Responsibilities Matrix", "Sec. 2.2"),
        ("Table 3.1", "Literature Comparison Matrix: Prior Work vs. Our Phase 1 Approach", "Sec. 3.3"),
        ("Table 4.1", "Project Risk Identification and Mitigation Plan", "Sec. 4.2"),
        ("Table 8.1", "Phase 1 Verification & Validation Test Cases", "Sec. 8.3"),
        ("Table 9.1", "Primary Benchmark Results (Model A vs. Model B, n=3 Seeds)", "Sec. 9.2"),
        ("Table 9.2", "Per-SNR Performance Breakdown (Clean, 0 dB, 10 dB, 20 dB)", "Sec. 9.2"),
        ("Table 9.3", "Per-Attack Vulnerability Breakdown Across ASVspoof 2019 LA (A07–A19)", "Sec. 9.2"),
    ]
    add_styled_table(doc, ["Table No.", "Table Caption", "Section"], lot_rows, col_widths=[1.0, 4.8, 0.8])

    # ==================================================================
    # CHAPTER 1: INTRODUCTION
    # ==================================================================
    add_chapter_heading(doc, "1", "Introduction")

    add_sec_heading(doc, "1.1 Introduction on Topics")
    add_p(doc,
          "Rapid advances in neural Text-to-Speech (TTS) and Voice Conversion (VC) systems—such as Tacotron 2, WaveRNN, "
          "WaveGlow, and CycleGAN—enable the synthesis of highly natural cloned speech. While audio anti-spoofing "
          "countermeasures such as AASIST (Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks) "
          "achieve below 1% Equal Error Rate (EER) on clean studio benchmarks like ASVspoof 2019 Logical Access (LA), "
          "practical voice biometrics operate in uncontrolled acoustic environments containing street noise, cafe chatter, "
          "air conditioning, and room reverberation.")

    add_sec_heading(doc, "1.2 Motivation")
    add_p(doc,
          "Voice cloning is increasingly exploited in high-impact financial fraud, social engineering, and banking voice "
          "authentication bypass. Adversaries rarely transmit pristine studio audio; instead, they deliberately inject "
          "background noise and reverberation—known as acoustic laundering—to mask synthetic vocoder artifacts. "
          "Understanding why clean-trained detectors fail under acoustic laundering and whether off-the-shelf speech "
          "enhancement can restore reliability is critical for real-world deployment.")

    add_sec_heading(doc, "1.3 Problem Statement")
    add_p(doc,
          "State-of-the-art audio deepfake detectors overfit to microscopic high-frequency spectral and phase artifacts "
          "present only in clean studio recordings. When exposed to 0 dB additive noise, baseline AASIST degrades to "
          "49.22% EER (random guessing). Furthermore, naive test-time speech enhancement introduces perceptual smoothing "
          "and phase distortions that detectors mistake for spoofing cues, leaving a ~27% unrecovered error gap.")

    add_sec_heading(doc, "1.4 Objectives")
    add_bullet(doc, "Objective 1", "Replicate the state-of-the-art AASIST baseline (Model A) on clean ASVspoof 2019 LA and quantify its degradation under 0, 10, and 20 dB acoustic laundering.")
    add_bullet(doc, "Objective 2", "Evaluate independent off-the-shelf speech enhancers (MetricGAN+ and SepFormer) and diagnose the Speech Enhancement Distortion Paradox.")
    add_bullet(doc, "Objective 3", "Train a multi-condition noise-and-reverb-augmented detector (Model B) across three random seeds using Focal Loss and Stochastic Weight Averaging (SWA).")
    add_bullet(doc, "Objective 4", "Dissect performance across all 13 ASVspoof 2019 attack algorithms (A07–A19) to isolate neural vocoder vs. vocoder-free vulnerabilities.")

    add_sec_heading(doc, "1.5 Outline")
    add_p(doc,
          "Chapter 2 covers project organization and process methodology. Chapter 3 presents the literature survey and "
          "comparison matrix anchored on Anacin et al. (2026) and Ali et al. (2024). Chapter 4 details the project schedule "
          "and risk management. Chapters 5 and 6 present SRS and system design. Chapters 7 and 8 cover implementation and "
          "testing. Chapter 9 reports full experimental results, and Chapter 10 concludes with Phase 2 future scope.")

    # ==================================================================
    # CHAPTER 2: PROJECT ORGANIZATION
    # ==================================================================
    add_chapter_heading(doc, "2", "Project Organization")

    add_sec_heading(doc, "2.1 Software Process Models")
    add_p(doc,
          "This project follows an Iterative and Incremental Machine Learning Research Lifecycle. Each experimental phase "
          "proceeds through hypothesis formulation, reproducible dataset construction, controlled model training with strict "
          "Dev-set checkpointing, multi-seed evaluation, and error-mode diagnosis before advancing to the next iteration.")

    add_sec_heading(doc, "2.2 Roles and Responsibilities")
    roles_rows = [
        ("Data & Laundering Engineer", "ASVspoof 2019 LA partitioning, 10k balanced subsetting, MS-SNSD noise & OpenSLR RIR mixing (0/10/20 dB)."),
        ("Speech Enhancement Lead", "Batch GPU preprocessing with SpeechBrain MetricGAN+ & SepFormer; throughput optimization (48 files/sec)."),
        ("Model Training & Optimization", "AASIST Model B training (100 epochs x 3 seeds), Focal Loss tuning, SWA, FP16 AMP memory profiling."),
        ("Evaluation & Documentation", "EER/ROC scoring, per-SNR & per-attack dissection (A07–A19), 300-DPI visualization suite, report & PPTX."),
    ]
    add_styled_table(doc, ["Role", "Core Responsibilities (Phase 1)"], roles_rows,
                     caption="Table 2.1: Team Roles and Responsibilities Matrix", col_widths=[2.1, 4.5])

    # ==================================================================
    # CHAPTER 3: REVIEW OF LITERATURE
    # ==================================================================
    add_chapter_heading(doc, "3", "Review of Literature")

    add_sec_heading(doc, "3.1 Introduction")
    add_p(doc,
          "Research in audio anti-spoofing has progressed from handcrafted spectral features to end-to-end raw-waveform "
          "architectures. However, real-world robustness against additive noise and reverberation remains an open challenge, "
          "addressed by two largely separate defense paradigms: train-time data augmentation and test-time speech enhancement.")

    add_sec_heading(doc, "3.2 Related Works with Citation of References")
    add_bullet(doc, "RawNet2 (Tak et al., ICASSP 2021) [8]", "Demonstrated competitive end-to-end spoofing detection directly on raw waveforms (4.66% EER on ASVspoof 2019 LA), though sensitive to channel degradation.")
    add_bullet(doc, "AASIST (Jung et al., ICASSP 2022) [7]", "Introduced heterogeneous spectro-temporal graph attention networks, achieving 0.83% EER on clean ASVspoof 2019 LA. Serves as our detector backbone.")
    add_bullet(doc, "Ali et al. (ACM IH&MMSec / ASVspoof 2024 — Primary Base Paper) [13, 20]", "Peer-reviewed published work (pp. 101–112) that built the ASVspoof Laundering Database and trained AASIST with noise/RIR augmentation on ASVspoof 5, without evaluating test-time speech enhancement.")
    add_bullet(doc, "Wang et al. & TL-SEJ (Interspeech 2023 / IEICE 2025) [28, 29]", "Jointly trained a U-Net speech enhancer with an anti-spoofing back-end, showing gains over cascaded pipelines but requiring full joint retraining of the enhancer.")
    add_bullet(doc, "Sen et al. (arXiv 2025) [16]", "Benchmarked self-supervised backbones (WavLM, wav2vec 2.0) under MS-SNSD noise (35 to -5 dB), finding 10–15% EER gains from multi-condition fine-tuning, without testing SE.")
    add_bullet(doc, "Trachu et al. (Interspeech 2025) [30]", "Extracted and amplified SE residual artifacts for spoofing detection, proving that standard SE strips detection-relevant spoofing cues.")
    add_bullet(doc, "Anacin et al. (arXiv:2603.14767, March 2026 — Secondary Reference) [31]", "Latest 2026 preprint evaluating AASIST on ASVspoof 2019 LA under 0–20 dB noise with independent SEGAN and MetricGAN+. Found that MetricGAN+ yields the highest perceptual quality (PESQ) yet the worst EER (40.40% at 0 dB cafeteria noise), while leaving detector training clean and omitting reverberation.")

    add_sec_heading(doc, "3.3 Conclusion of Survey")
    add_p(doc,
          "Prior studies either train with noise without SE [16, 20], require joint retraining of the speech enhancer [28, 29], "
          "or evaluate independent off-the-shelf enhancers on clean-trained detectors [31]. Nobody has measured how a "
          "noise-and-reverb-augmented detector behaves when paired with independent, off-the-shelf enhancers—which is the "
          "exact real-world plug-and-play gap our project addresses.")

    lit_rows = [
        ("Ali et al. (2024) [Primary Base]", "Yes (Noise + RIR)", "No", "—", "ASVspoof 5", "Published; no SE, no clean baseline"),
        ("Sen et al. (2025)", "Yes (Multi-cond.)", "No", "—", "ASVspoof 2021 DF", "SSL only; no SE tested"),
        ("Wang et al. (2023)", "—", "Yes (U-Net)", "Yes (Joint)", "ASVspoof 2019 LA", "Requires enhancer retraining"),
        ("TL-SEJ (2024/2025)", "Yes (On-the-fly)", "Yes (U-Net)", "Yes (Joint)", "ASVspoof 2019 LA", "Cannot use off-the-shelf SE"),
        ("Trachu et al. (2025)", "—", "SE Residual Amp.", "No", "ASVspoof 2019 / 21", "Artifact amplifier only"),
        ("Anacin et al. (2026) [Secondary]", "No (Clean only)", "Yes (SEGAN, MetricGAN+)", "No (Independent)", "ASVspoof 2019 LA", "Preprint; no RIR, MetricGAN+ fails"),
        ("OURS (Phase 1)", "Yes (MS-SNSD + RIRs)", "Yes (MetricGAN+, SepFormer)", "No (Independent)", "ASVspoof 2019 LA", "22.05% EER; flips MetricGAN+"),
    ]
    add_styled_table(doc, ["Study", "Train Aug.", "Test SE", "Joint?", "Dataset", "Gap / Advantage"],
                     lit_rows, caption="Table 3.1: Literature Comparison Matrix — Prior Work vs. Ours",
                     highlight_last=True, col_widths=[1.4, 1.0, 1.2, 0.9, 1.0, 1.1])

    # ==================================================================
    # CHAPTER 4: PROJECT MANAGEMENT PLAN
    # ==================================================================
    add_chapter_heading(doc, "4", "Project Management Plan")

    add_sec_heading(doc, "4.1 Schedule of the Project (Gantt Chart)")
    add_p(doc,
          "Phase 1 was executed over a structured 12-week schedule covering literature review, corpus laundering, "
          "multi-seed model training (17.2 hours per seed on T4 GPU), cross-condition scoring, and deliverable preparation.")
    add_figure(doc, "fig_gantt_chart.png", "Figure 4.1: Phase 1 Project Schedule (12-Week Gantt Chart)", width_in=6.2)

    add_sec_heading(doc, "4.2 Risk Identification")
    risk_rows = [
        ("GPU Out-of-Memory (OOM)", "High", "Enabled PyTorch FP16 AMP, cutting VRAM by 69% (14.6 GB to 4.5 GB) for batch size 64."),
        ("Evaluation Data Leakage", "Critical", "Strict Train (25,380) / Dev (24,844) / Eval isolation; checkpoints selected solely on Dev EER."),
        ("Single-Seed Variance Bias", "Medium", "Trained Model B across 3 independent seeds (42, 123, 2024) and reported Mean ± SD."),
        ("Colab Session Timeouts", "Medium", "Checkpointed every epoch to Google Drive and packed tar archives for fast /content/fast I/O."),
    ]
    add_styled_table(doc, ["Identified Risk", "Severity", "Mitigation Strategy Implemented"],
                     risk_rows, caption="Table 4.1: Project Risk Identification and Mitigation Plan", col_widths=[1.8, 0.9, 3.9])

    # ==================================================================
    # CHAPTER 5: SOFTWARE REQUIREMENT SPECIFICATIONS
    # ==================================================================
    add_chapter_heading(doc, "5", "Software Requirement Specifications")

    add_sec_heading(doc, "5.1 Product Overview")
    add_p(doc,
          "The system is a modular Python/PyTorch research pipeline for generating acoustically laundered audio benchmarks, "
          "training noise-robust AASIST countermeasures, preprocessing degraded speech with SpeechBrain enhancers, and "
          "computing biometric EER, ROC/AUC, and per-attack diagnostics.")

    add_sec_heading(doc, "5.2 External Interface Requirements")
    add_p(doc, "The pipeline interfaces with local/Drive FLAC/WAV audio corpora, ASVspoof 2019 protocol metadata files, and pretrained SpeechBrain HuggingFace checkpoints.")

    add_sec_heading(doc, "5.3 User Interfaces")
    add_p(doc, "Operated via reproducible CLI scripts (train_model.py, run_eval.py, summarize_results.py) and Google Colab notebooks, outputting Markdown/CSV benchmark tables and 300-DPI PNG/PDF figures.")

    add_sec_heading(doc, "5.4 Hardware Interfaces")
    add_p(doc, "Requires an NVIDIA CUDA-capable GPU (tested on a single NVIDIA Tesla T4 with 16 GB VRAM; peak utilization 4.5 GB under FP16 AMP) and >=30 GB fast local SSD scratch space.")

    add_sec_heading(doc, "5.5 Software Interfaces")
    add_p(doc, "Python 3.10+, PyTorch (with torch.cuda.amp), torchaudio, SpeechBrain (MetricGAN+ & SepFormer), NumPy, Matplotlib, python-pptx, and python-docx.")

    add_sec_heading(doc, "5.6 Communication Interfaces")
    add_p(doc, "High-speed tar archive streaming between Google Drive (/content/drive) and local NVMe scratch (/content/fast), plus Git/GitHub synchronization for code and result tables.")

    add_sec_heading(doc, "5.7 Functional Requirements")
    add_bullet(doc, "FR-1", "Mix clean speech with MS-SNSD noise and OpenSLR RIRs at calibrated 0, 10, and 20 dB SNRs.")
    add_bullet(doc, "FR-2", "Train AASIST with Focal Loss, Cosine Annealing, and SWA while logging per-epoch loss and Dev EER.")
    add_bullet(doc, "FR-3", "Score all 11 acoustic/enhancement conditions and export main, per-SNR, and per-attack (A07–A19) tables.")

    # ==================================================================
    # CHAPTER 6: DESIGN
    # ==================================================================
    add_chapter_heading(doc, "6", "Design")

    add_sec_heading(doc, "6.1 Architecture Design")
    add_p(doc,
          "Figure 6.1 illustrates our two-branch experimental architecture. Branch 1 evaluates pretrained clean AASIST "
          "(Model A) across clean, noisy, and enhanced conditions. Branch 2 trains Model B with +30% MS-SNSD noise and "
          "simulated RIRs, applying Focal Loss and SWA before synergistic evaluation with MetricGAN+ and SepFormer.")
    add_figure(doc, "fig_architecture_design.png", "Figure 6.1: Two-Branch System Architecture Design", width_in=6.3)

    add_sec_heading(doc, "6.2 Graphical User Interface")
    add_p(doc,
          "Interactive execution is provided through structured Google Colab notebooks and automated presentation-ready "
          "visual dashboards (11 standalone 300-DPI charts) summarizing EER, ROC curves, confusion matrices, and GPU metrics.")

    add_sec_heading(doc, "6.3 Sequence Diagram")
    add_p(doc,
          "Figure 6.2 traces the end-to-end runtime sequence from audio loading and laundering through optional speech "
          "enhancement, AASIST graph attention inference, and EER/attack table generation.")
    add_figure(doc, "fig_sequence_diagram.png", "Figure 6.2: Acoustic Laundering & Multi-Condition Evaluation Sequence", width_in=6.2)

    add_sec_heading(doc, "6.4 Component Design")
    add_bullet(doc, "Laundering Builder", "Applies calibrated SNR mixing (0, 10, 20 dB) and RIR convolution.")
    add_bullet(doc, "SE Wrapper", "Runs batched GPU inference for MetricGAN+ and SepFormer at up to 48 files/sec.")
    add_bullet(doc, "AASIST Classifier", "SincNet front-end + Heterogeneous Spectro-Temporal Graph Attention (HS-GAL) readout.")
    add_bullet(doc, "Scoring Engine", "Computes pooled EER, per-SNR EER, and per-attack (A07–A19) EER across seeds.")

    # ==================================================================
    # CHAPTER 7: IMPLEMENTATION
    # ==================================================================
    add_chapter_heading(doc, "7", "Implementation")

    add_sec_heading(doc, "7.1 Tools Introduction")
    add_p(doc, "Implemented using Python 3.10+, PyTorch, Google Colab (Tesla T4 GPU), and Git/GitHub for version control.")

    add_sec_heading(doc, "7.2 Technology Introduction")
    add_p(doc, "Core technologies include AASIST graph attention networks, SpeechBrain MetricGAN+ (adversarial PESQ-optimized SE), SepFormer (Transformer speech separation), Focal Loss, Stochastic Weight Averaging (SWA), and FP16 AMP.")

    add_sec_heading(doc, "7.3 Overall View of the Project in Terms of Implementation")
    add_p(doc, "The repository is organized into modular scripts under scripts/, balanced evaluation protocols under configs/, and verified CSV/Markdown/figure outputs under results/.")

    add_sec_heading(doc, "7.4 Explanation of Algorithm and How It Is Being Implemented")
    add_p(doc,
          "Model B is trained for 100 epochs with Adam (lr_max = 1e-4, weight_decay = 1e-4) and Cosine Annealing down to "
          "1e-6. Focal Loss (gamma = 2.0, alpha = 0.5) down-weights easy clean utterances so gradients focus on hard, "
          "noise-degraded boundaries. During epochs 80–99, SWA averages weights at a constant 1e-5 learning rate to settle "
          "into flat minima resilient to unseen noise.")

    add_sec_heading(doc, "7.5 Information About the Implementation of Modules")
    add_bullet(doc, "build_noisy_set.py", "Generates 30,000 noisy evaluation utterances (10k subset x 3 SNRs).")
    add_bullet(doc, "build_enhanced_set.py", "Applies MetricGAN+ and SepFormer across noisy eval sets with FP16 GPU batching.")
    add_bullet(doc, "train_model.py", "Trains AASIST Model B with +30% MS-SNSD + RIR augmentation, Focal Loss, AMP, and SWA.")
    add_bullet(doc, "run_eval.py & summarize_results.py", "Scores checkpoints across all 11 conditions and aggregates n=3 Mean ± SD tables.")

    # ==================================================================
    # CHAPTER 8: TESTING
    # ==================================================================
    add_chapter_heading(doc, "8", "Testing")

    add_sec_heading(doc, "8.1 Introduction")
    add_p(doc, "Testing validates functional correctness, zero data leakage, numerical stability, and statistical reproducibility across multiple random seeds.")

    add_sec_heading(doc, "8.2 Testing Tools and Environment")
    add_p(doc, "Executed on Google Colab (single NVIDIA T4 16 GB GPU) using the ASVspoof 2019 LA 10,000-file balanced eval subset and 24,844-file Dev partition.")

    add_sec_heading(doc, "8.3 Test Cases")
    tc_rows = [
        ("TC-01", "Clean Baseline Replication", "Model A on ASVspoof 2019 LA Eval", "EER <= 1.0%", "0.83% (Full) / 0.78% (Sub) — PASS"),
        ("TC-02", "Acoustic Laundering Stress", "Model A on 0, 10, 20 dB Noisy", "Measure degradation", "49.22% / 31.20% / 21.90% — PASS"),
        ("TC-03", "Independent SE Test", "Model A + MetricGAN+ / SepFormer", "Check paradox hypothesis", "29.17% / 23.25% Avg EER — PASS"),
        ("TC-04", "Zero Leakage Dev Selection", "Select Model B on Dev set only", "Dev EER < 1.0%", "0.787% at Epoch 66 — PASS"),
        ("TC-05", "Multi-Seed Reproducibility", "Model B Seeds 42, 123, 2024", "Consistent SE gain", "22.05% ± 3.14% (MetricGAN+) — PASS"),
        ("TC-06", "FP16 AMP Memory Budget", "Batch Size 64 on 16 GB T4", "VRAM < 8.0 GB", "4.5 GB (69% saved) — PASS"),
    ]
    add_styled_table(doc, ["ID", "Test Case", "Input / Condition", "Expected", "Observed Result"],
                     tc_rows, caption="Table 8.1: Phase 1 Verification & Validation Test Cases", col_widths=[0.6, 1.5, 1.7, 1.2, 1.6])

    # ==================================================================
    # CHAPTER 9: RESULTS & PERFORMANCE ANALYSIS
    # ==================================================================
    add_chapter_heading(doc, "9", "Results & Performance Analysis")

    add_sec_heading(doc, "9.1 Result Snapshots")
    add_p(doc, "Figures 9.1 through 9.9 present the verified empirical benchmarks, training convergence, and hardware profiling snapshots.")
    add_figure(doc, "01_main_benchmark.png", "Figure 9.1: Primary Benchmark — Model A vs. Model B Across Clean, Noisy, and Enhanced Conditions", width_in=5.8)
    add_figure(doc, "02_noise_level_cliff.png", "Figure 9.2: Noise Level Degradation Cliff Across Clean, 20 dB, 10 dB, and 0 dB SNR", width_in=5.8)
    add_figure(doc, "03_enhancement_paradox.png", "Figure 9.3: The Speech Enhancement Paradox (0.8% Clean vs. 27.5% Enhanced Gap)", width_in=5.8)
    add_figure(doc, "04_attack_types.png", "Figure 9.4: Vulnerability Dissection by Deepfake Attack Category", width_in=5.8)
    add_figure(doc, "05_ml_training_loss.png", "Figure 9.5: Model B Training Focal Loss Convergence (100 Epochs, Seed 123)", width_in=5.8)
    add_figure(doc, "06_ml_validation_eer.png", "Figure 9.6: Model B Development Set Validation EER (Best Epoch 66: 0.787%)", width_in=5.8)
    add_figure(doc, "08_ml_confusion_matrix.png", "Figure 9.7: Normalized Confusion Matrices at 0 dB EER Threshold (50.8% vs. 72.0%)", width_in=5.8)
    add_figure(doc, "09_roc_curve.png", "Figure 9.8: ROC Curves & AUC Restoration (0.510 Baseline Noisy to 0.810 Defense)", width_in=5.6)
    add_figure(doc, "10_gpu_runtime.png", "Figure 9.9: GPU Training Runtime & FP16 AMP VRAM Optimization (69% Memory Saved)", width_in=5.8)

    add_sec_heading(doc, "9.2 Comparison Results Tables")
    main_rows = [
        ("Model A (pretrained, clean)", "0.83%", "34.11%", "29.17%", "23.25%"),
        ("Model B (noise-augmented, n=3)", "12.93 ± 9.22%", "26.73 ± 9.90%", "22.05 ± 3.14%", "26.45 ± 6.85%"),
    ]
    add_styled_table(doc, ["Model", "Clean (Full)", "Noisy (Avg)", "MetricGAN+ (Avg)", "SepFormer (Avg)"],
                     main_rows, caption="Table 9.1: Primary Benchmark Results (EER %, Lower is Better)", highlight_last=True,
                     col_widths=[2.0, 1.1, 1.15, 1.2, 1.15])

    snr_rows = [
        ("Model A (clean)", "noisy", "0.78%", "49.22%", "31.20%", "21.90%"),
        ("Model A (clean)", "metricgan", "0.78%", "39.73%", "25.78%", "22.00%"),
        ("Model A (clean)", "sepformer", "0.78%", "27.52%", "22.75%", "19.48%"),
        ("Model B (n=3)", "noisy", "13.31 ± 9.28%", "36.34 ± 10.36%", "24.41 ± 9.97%", "19.44 ± 9.38%"),
        ("Model B (n=3)", "metricgan", "13.31 ± 9.28%", "28.00 ± 2.15%", "20.20 ± 3.30%", "17.95 ± 4.42%"),
        ("Model B (n=3)", "sepformer", "13.31 ± 9.28%", "29.52 ± 4.90%", "25.62 ± 7.27%", "24.22 ± 8.39%"),
    ]
    add_styled_table(doc, ["Model", "Processing", "Clean Subset", "0 dB", "10 dB", "20 dB"],
                     snr_rows, caption="Table 9.2: Per-SNR EER (%) Breakdown Across 10,000 Balanced Eval Trials",
                     col_widths=[1.3, 0.9, 1.1, 1.1, 1.1, 1.1])

    atk_rows = [
        ("A09 (Vocoder-Free)", "0.00%", "28.86%", "21.45%", "8.74 ± 1.89%"),
        ("A11 (Griffin-Lim)", "0.17%", "34.36%", "27.00%", "11.01 ± 2.61%"),
        ("A13 (CycleGAN VC)", "0.17%", "35.60%", "32.27%", "11.69 ± 3.90%"),
        ("A17 (Neural Filter)", "1.28%", "29.52%", "34.03%", "38.39 ± 5.80%"),
        ("A18 (WaveRNN)", "2.90%", "32.50%", "32.46%", "41.84 ± 4.85%"),
        ("A19 (WaveGlow)", "0.46%", "28.59%", "24.81%", "37.06 ± 8.67%"),
    ]
    add_styled_table(doc, ["Attack ID", "A Clean", "A Noisy", "A MetricGAN+", "B + MetricGAN+ (n=3)"],
                     atk_rows, caption="Table 9.3: Key Per-Attack EER (%) Comparison (Vocoder-Free vs. Neural Vocoders)",
                     col_widths=[1.6, 0.9, 1.0, 1.2, 1.9])

    add_sec_heading(doc, "9.3 Performance Analysis")
    add_bullet(doc, "Enhancement Synergy Flip", "On clean Model A, MetricGAN+ performs poorly (39.73% at 0 dB). On noise-augmented Model B, MetricGAN+ becomes the strongest defense (22.05% ± 3.14% avg, 28.00% at 0 dB, 17.95% at 20 dB)—a 35.4% relative error reduction over noisy Model A.")
    add_bullet(doc, "Attack-Level Mechanism", "Vocoder-free and VC attacks (A09, A11, A13) retain coarse spectral flaws that Model B + MetricGAN+ catches at 8.74%–11.69% EER, whereas neural vocoders (A17–A19) rely on subtle phase bands masked by noise (37%–42% EER).")
    add_bullet(doc, "Training & Efficiency", "Seed 123 Focal Loss converged from 0.01795 to 0.00025 over 100 epochs (best Dev EER 0.787% at Epoch 66), while FP16 AMP reduced VRAM by 69% (14.6 GB to 4.5 GB).")

    # ==================================================================
    # CHAPTER 10: CONCLUSION & FUTURE WORK
    # ==================================================================
    add_chapter_heading(doc, "10", "Conclusion and Scope for Future Work")
    add_p(doc,
          "Phase 1 successfully established a reproducible 30,000+ file acoustic laundering benchmark, proved that "
          "clean-trained AASIST collapses to 49.22% EER at 0 dB SNR, diagnosed the Speech Enhancement Distortion Paradox, "
          "and validated a multi-condition Model B + MetricGAN+ defense achieving 22.05% ± 3.14% EER across three seeds.")
    add_p(doc, "Scope for Phase 2:")
    add_bullet(doc, "Joint End-to-End Fine-Tuning", "Connect the speech enhancer and AASIST into a single differentiable pipeline to preserve forensic phase cues.")
    add_bullet(doc, "Artifact-Aware Auxiliary Loss", "Penalize sensitivity to denoiser smearing and recover Model B's clean-audio precision (12.93% toward <2%).")
    add_bullet(doc, "Cross-Dataset & Edge Validation", "Benchmark on ASVspoof 2021 / In-The-Wild deepfakes and profile INT8 quantized real-time inference.")

    # ==================================================================
    # BIBLIOGRAPHY & PUBLICATION DETAILS
    # ==================================================================
    add_chapter_heading(doc, "", "Bibliography", page_break=True)
    refs = [
        "[1] Todisco et al., 'ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection,' Interspeech, 2019.",
        "[7] Jung et al., 'AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks,' ICASSP, 2022.",
        "[8] Tak et al., 'End-to-End Anti-Spoofing with RawNet2,' ICASSP, 2021.",
        "[13] Ali et al., 'ASVspoof Laundering Database: Evaluating Countermeasures Under Laundering Attacks,' ACM IH&MMSec, 2024.",
        "[16] Sen et al., 'Noise-Robust Synthetic Speech Detection via Multi-Condition SSL Fine-Tuning,' arXiv, 2025.",
        "[20] Ali et al., 'Augmentation through Laundering Attacks,' ASVspoof 2024 Workshop, 2024.",
        "[25] Fu et al., 'MetricGAN+: An Improved Version of MetricGAN for Speech Enhancement,' Interspeech, 2021.",
        "[28] Wang et al., 'Joint Training of Speech Enhancement and Anti-Spoofing,' Interspeech, 2023.",
        "[29] Wang et al., 'TL-SEJ / SECM-Joint: Joint Speech Enhancement and Countermeasure Optimization,' IEICE Trans., 2025.",
        "[30] Trachu et al., 'Amplifying Speech Enhancement Residuals for Spoofing Detection,' Interspeech, 2025.",
        "[31] Anacin et al., 'Impact of Independent Speech Enhancement on Noisy Audio Deepfake Detection,' arXiv, March 2026.",
    ]
    for ref in refs:
        add_p(doc, ref, size=10.5, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=4, line_spacing=1.2)

    add_sec_heading(doc, "Publication Details")
    add_p(doc,
          "Planned Manuscript Title: 'The Speech Enhancement Distortion Paradox in Acoustic Laundering: Evaluating "
          "Multi-Condition Graph Attention Countermeasures with Independent Speech Enhancers'. Target Venue: IEEE/ACM "
          "Workshop or Interspeech / ICASSP Student Research Track (Phase 2 extension).")

    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(OUT_REPO)
        print(f"Saved filled report to Repo:      {OUT_REPO}")
    except PermissionError:
        alt = OUT_REPO.with_name(OUT_REPO.stem + "_v2" + OUT_REPO.suffix)
        doc.save(alt)
        print(f"Saved filled report to Repo:      {alt}")
    try:
        doc.save(OUT_DOWNLOADS)
        print(f"Saved filled report to Downloads: {OUT_DOWNLOADS}")
    except PermissionError:
        print(f"Skipped Downloads (sandbox/locked); report is in Repo: {OUT_REPO}")


if __name__ == "__main__":
    build_report()
