"""
Generate clean, 300-DPI engineering diagrams for the Phase 1 Project Report:
  1. fig_gantt_chart.png (Section 4.1: Project Schedule Gantt Chart)
  2. fig_architecture_design.png (Section 6.1: Two-Branch System Architecture)
  3. fig_sequence_diagram.png (Section 6.3: Evaluation & Inference Sequence Diagram)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

FIGURES_DIR = Path(r"D:\mini project\mini_project_scaffold\results\figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def make_gantt_chart():
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=300)
    tasks = [
        ("Literature Survey & Gap Analysis", 1, 2, "#1B2A4A"),
        ("Dataset Setup (ASVspoof 2019, MS-SNSD, RIRs)", 2, 2, "#2563EB"),
        ("Model A Baseline Replication (0.83% EER)", 3, 2, "#2563EB"),
        ("Acoustic Laundering Set Generation (30k files)", 4, 2, "#DC2626"),
        ("Speech Enhancement Pipeline (MetricGAN+, SepFormer)", 5, 2, "#D97706"),
        ("Model B Multi-Condition Training (3 Seeds, 100 Ep)", 6, 4, "#16A34A"),
        ("Cross-Condition Scoring & Attack Dissection", 9, 2, "#7C3AED"),
        ("Phase 1 Report, Visuals & Presentation Prep", 10, 2, "#1B2A4A"),
    ]
    tasks_rev = list(reversed(tasks))

    for idx, (label, start, dur, col) in enumerate(tasks_rev):
        ax.barh(idx, dur, left=start, height=0.58, color=col, edgecolor="black", linewidth=0.8, alpha=0.92)
        ax.text(start + dur / 2, idx, f"W{start}–W{start+dur-1}", ha="center", va="center",
                color="white", fontsize=9, fontweight="bold")

    ax.set_yticks(range(len(tasks_rev)))
    ax.set_yticklabels([t[0] for t in tasks_rev], fontsize=10, fontweight="bold")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([f"Week {w}" for w in range(1, 13)], fontsize=9.5, fontweight="bold")
    ax.set_xlim(0.5, 12.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_title("Phase 1 Project Schedule (12-Week Execution Plan)", fontsize=13, fontweight="bold", pad=12, color="#1B2A4A")
    ax.set_xlabel("Project Timeline (Weeks)", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    out = FIGURES_DIR / "fig_gantt_chart.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def draw_box(ax, x, y, w, h, text, facecolor, edgecolor="#1B2A4A", textcolor="white", fontsize=9.5):
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                 facecolor=facecolor, edgecolor=edgecolor, linewidth=1.4)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=textcolor, fontsize=fontsize, fontweight="bold")


def make_architecture_diagram():
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(5.5, 5.1, "System Architecture: Acoustic Laundering Defense & Evaluation Pipeline",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1B2A4A")

    # Branch 1 (Top): Baseline Evaluation
    ax.text(0.2, 4.5, "BRANCH 1: Baseline (Model A) & Test-Time Speech Enhancement",
            fontsize=10.5, fontweight="bold", color="#DC2626")
    draw_box(ax, 0.2, 3.4, 1.8, 0.85, "ASVspoof 2019\nEval (10k Subset)", "#1B2A4A")
    draw_box(ax, 2.4, 3.4, 1.9, 0.85, "Acoustic Laundering\nMS-SNSD + RIRs\n(0, 10, 20 dB)", "#DC2626")
    draw_box(ax, 4.7, 3.4, 1.9, 0.85, "Off-the-Shelf SE\nMetricGAN+ /\nSepFormer", "#D97706")
    draw_box(ax, 7.0, 3.4, 1.8, 0.85, "Model A\nPretrained AASIST\n(Clean Weights)", "#334155")
    draw_box(ax, 9.2, 3.4, 1.6, 0.85, "EER Scoring\n34.11% Noisy\n23.25-29.17% SE", "#991B1B")

    for x0, x1 in [(2.02, 2.38), (4.32, 4.68), (6.62, 6.98), (8.82, 9.18)]:
        ax.annotate("", xy=(x1, 3.82), xytext=(x0, 3.82),
                    arrowprops=dict(arrowstyle="->", lw=2, color="#475569"))

    # Branch 2 (Bottom): Multi-Condition Defense
    ax.text(0.2, 2.6, "BRANCH 2: Proposed Multi-Condition Defense (Model B, n=3 Seeds)",
            fontsize=10.5, fontweight="bold", color="#16A34A")
    draw_box(ax, 0.2, 1.4, 1.8, 0.9, "ASVspoof Train\n(25,380 files) +\n30% Noise & RIRs", "#1B2A4A")
    draw_box(ax, 2.4, 1.4, 1.9, 0.9, "AASIST Training\nFocal Loss (γ=2.0)\nFP16 AMP, 100 Ep", "#2563EB")
    draw_box(ax, 4.7, 1.4, 1.9, 0.9, "SWA & Dev Select\nEpochs 80-99\nBest Ep 66 (0.79%)", "#2563EB")
    draw_box(ax, 7.0, 1.4, 1.8, 0.9, "Model B (SWA)\n+ MetricGAN+\nFront-End", "#16A34A")
    draw_box(ax, 9.2, 1.4, 1.6, 0.9, "Best Defense\n22.05% ± 3.14%\n(-35.4% Rel. Cut)", "#15803D")

    for x0, x1 in [(2.02, 2.38), (4.32, 4.68), (6.62, 6.98), (8.82, 9.18)]:
        ax.annotate("", xy=(x1, 1.85), xytext=(x0, 1.85),
                    arrowprops=dict(arrowstyle="->", lw=2, color="#16A34A"))

    # Bottom note box
    draw_box(ax, 0.2, 0.25, 10.6, 0.7,
             "AASIST Core: Raw Waveform -> SincNet Front-End -> Heterogeneous Spectro-Temporal Graph Attention (HS-GAL) -> Readout -> Bonafide / Spoof Score",
             "#EFF6FF", edgecolor="#2563EB", textcolor="#1E293B", fontsize=9.5)

    plt.tight_layout()
    out = FIGURES_DIR / "fig_architecture_design.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_sequence_diagram():
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(5.25, 4.95, "Sequence Diagram: Acoustic Laundering & Multi-Condition Evaluation Flow",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#1B2A4A")

    actors = [
        (1.0, "Dataset &\nNoise Builder"),
        (3.1, "Speech Enhancer\n(MetricGAN+/SepFormer)"),
        (5.4, "AASIST Detector\n(Model A / Model B)"),
        (7.7, "EER & Attack\nScorer"),
        (9.6, "Results &\nVisuals"),
    ]
    for x, name in actors:
        draw_box(ax, x - 0.85, 4.15, 1.7, 0.55, name, "#1B2A4A", fontsize=8.8)
        ax.plot([x, x], [0.4, 4.15], linestyle="--", color="#94A3B8", lw=1.4)

    msgs = [
        (1.0, 3.1, 3.7, "1. Load Clean/Noisy Audio (0, 10, 20 dB)", "#DC2626"),
        (3.1, 5.4, 3.15, "2. Output Denoised Waveform (48 files/s)", "#D97706"),
        (1.0, 5.4, 2.6, "3. Direct Noisy Trial (Bypass SE)", "#2563EB"),
        (5.4, 5.4, 2.05, "4. Graph Attention + SWA Inference", "#1B2A4A"),
        (5.4, 7.7, 1.5, "5. Bonafide / Spoof Log-Likelihood Scores", "#16A34A"),
        (7.7, 9.6, 0.95, "6. Compute EER, Per-SNR & A07-A19 Tables", "#7C3AED"),
    ]
    for x0, x1, y, label, col in msgs:
        if x0 == x1:
            ax.annotate("", xy=(x0 + 0.05, y - 0.2), xytext=(x0 + 0.05, y + 0.1),
                        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-1.5", lw=1.8, color=col))
            ax.text(x0 + 0.25, y - 0.05, label, fontsize=8.8, fontweight="bold", color=col, va="center")
        else:
            ax.annotate("", xy=(x1, y), xytext=(x0, y),
                        arrowprops=dict(arrowstyle="->", lw=2, color=col))
            ax.text((x0 + x1) / 2, y + 0.12, label, ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold", color=col)

    plt.tight_layout()
    out = FIGURES_DIR / "fig_sequence_diagram.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_gantt_chart()
    make_architecture_diagram()
    make_sequence_diagram()
