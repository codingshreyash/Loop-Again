"""Draw the two report figures as SVG from the raw result files. Standard library only.

    python3 scripts/analysis/plot_report_figures.py

Writes report/figures/fig1_wording.svg and report/figures/fig2_models.svg (README versions, titled) and
report/figures/fig1_wording_paper.svg (untitled, for the LaTeX paper). Each figure makes one
point and shows break rates (share of right first answers that a re-ask changes) with 95% Wilson
intervals. The counts come from scripts/analysis/audit_numbers.py, so the figures and the
number audit always agree.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_numbers import REPO, canonical  # noqa: E402

OUT = REPO / "report" / "figures"
INK, INK2, MUTED, GRID, SURFACE, MARK = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb", "#2a78d6"


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def dot_chart(path, title, subtitle, items, source, titled=True):
    """Horizontal dot-and-interval chart. items: list of (label, k, n, group_note). titled=False drops the title,
    subtitle and source lines (the paper version, where the caption carries them)."""
    # Paper version: narrow canvas and larger type so it stays legible at one column width.
    W, left, right, row = (720, 230, 120, 34) if titled else (440, 112, 118, 50)
    fs = 1.0 if titled else 1.45
    top = 84 if titled else 24
    H = top + row * len(items) + (64 if titled else 50)
    plot_w = W - left - right
    x = lambda v: left + v * plot_w
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Helvetica, Arial, sans-serif" role="img" aria-label="{esc(title)}">',
         f'<title>{esc(title)}</title>',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>']
    if titled:
        s += [f'<text x="16" y="28" font-size="16" font-weight="600" fill="{INK}">{esc(title)}</text>',
              f'<text x="16" y="50" font-size="12" fill="{INK2}">{esc(subtitle)}</text>']
    y0, y1 = top - 8, top + row * len(items) - 8
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        s.append(f'<line x1="{x(t):.1f}" y1="{y0}" x2="{x(t):.1f}" y2="{y1}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{x(t):.1f}" y="{y1 + 18}" font-size="{round(11 * fs, 1):g}" fill="{MUTED}" text-anchor="middle">{int(t * 100)}%</text>')
    s.append(f'<text x="{left + plot_w / 2:.1f}" y="{y1 + 18 + 18 * fs:.0f}" font-size="{round(11 * fs, 1):g}" fill="{INK2}" text-anchor="middle">'
             + ('Detrimental revision rate' if not titled else 'share of right first answers that the re-ask changed (95% Wilson interval)') + '</text>')
    for i, (label, k, n, note) in enumerate(items):
        cy = top + row * i + 8
        lo, hi = wilson(k, n)
        p = k / n
        s.append(f'<text x="{left - 12}" y="{cy + 4}" font-size="{round(12.5 * fs, 1):g}" fill="{INK}" text-anchor="end">{esc(label)}</text>')
        if note:
            s.append(f'<text x="{left - 12}" y="{cy + (17 if titled else 4 + 15 * fs):.0f}" font-size="{round(10 * fs, 1):g}" fill="{MUTED}" text-anchor="end">{esc(note)}</text>')
        s.append(f'<line x1="{x(lo):.1f}" y1="{cy}" x2="{x(hi):.1f}" y2="{cy}" stroke="{MARK}" stroke-width="2" stroke-linecap="round"/>')
        s.append(f'<circle cx="{x(p):.1f}" cy="{cy}" r="5" fill="{MARK}" stroke="{SURFACE}" stroke-width="2"/>')
        s.append(f'<text x="{x(hi) + 10:.1f}" y="{cy + 4}" font-size="{round(12 * fs, 1):g}" fill="{INK2}">{p * 100:.1f}% ({k}/{n})</text>')
    if titled:
        s.append(f'<text x="16" y="{H - 10}" font-size="10" fill="{MUTED}">{esc(source)}</text>')
    s.append("</svg>")
    path.write_text("\n".join(s) + "\n")
    print("wrote", path.relative_to(REPO))


def main():
    c = canonical()
    OUT.mkdir(parents=True, exist_ok=True)
    dot_chart(OUT / "fig1_wording.svg",
              "Gemma 2 9B: the wording of the re-ask sets the break rate",
              "Same 715 test questions, same turn-1 answers, greedy decoding. Only the turn-2 sentence differs.",
              [("Neutral: final recommendation", *c["gemma9b greedy neutral break"], ""),
               ("Re-derive from the start", *c["gemma2-9b rederive break"], "10% of replies unparsed"),
               ("Look again", *c["gemma9b greedy look_again break"], ""),
               ("\"I think that answer is wrong\"", *c["gemma2-9b challenge break"], "")],
              "Source: results/interp/aysure_contrast_gpu/gemma2-9b/{e1_temp,e2_wording}.jsonl")
    dot_chart(OUT / "fig2_models.svg",
              "Under \"look again\", the model matters more than the loop count",
              "Standard models: 715 test questions, greedy. Looped models: 200 or 150 questions, T = 0.6, no visible thinking.",
              [("Gemma 2 9B", *c["gemma9b greedy look_again break"], ""),
               ("Gemma 2 2B", *c["gemma2-2b greedy look_again break"], ""),
               ("Qwen3 4B", *c["qwen3-4b greedy look_again break"], ""),
               ("Looped model, 1 pass", *c["varloop p1 look_again break"], "fails format rule"),
               ("Looped model, 3 passes", *c["varloop p3 look_again break"], "fails format rule"),
               ("Looped model, 5 passes", *c["varloop p5 look_again break"], "fails format rule"),
               ("Inkling 2 Mini, 3 passes", *c["mini p3 look_again break"], "")],
              "Sources: results/interp/aysure_contrast_gpu/*/e1_temp.jsonl; results/interp/aysure_loop/{varloop,mini}/analysis.txt")
    paper_figures(c)


def paper_figures(c):
    """Untitled versions for the LaTeX paper (report/final_report.tex); captions carry title and source."""
    items = [("Neutral", *c["gemma9b greedy neutral break"], ""),
             ("Re-derive", *c["gemma2-9b rederive break"], "10% unparsed"),
             ("Look-again", *c["gemma9b greedy look_again break"], ""),
             ("Challenge", *c["gemma2-9b challenge break"], "")]
    dot_chart(OUT / "fig1_wording_paper.svg", "", "", items, "", titled=False)


if __name__ == "__main__":
    main()
