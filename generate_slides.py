"""Generate the Wasureru Keiretsu pitch deck (4 slides) as .pptx.

Reuses the same dark palette as the website / Gradio UI:
  bg #0b0f17, panel #121826, ink #e6edf7, accent #6ee7b7, cyan #67e8f9, warn #fbbf24.

Run:
    .venv/Scripts/python.exe generate_slides.py
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "slides"
OUT_DIR.mkdir(exist_ok=True)
OUT_PATH = OUT_DIR / "wasureru_keiretsu.pptx"

BG     = RGBColor(0x0B, 0x0F, 0x17)
PANEL  = RGBColor(0x12, 0x18, 0x26)
PANEL2 = RGBColor(0x18, 0x20, 0x33)
BORDER = RGBColor(0x1F, 0x2A, 0x3D)
INK    = RGBColor(0xE6, 0xED, 0xF7)
INK2   = RGBColor(0xC8, 0xD1, 0xE2)
MUTED  = RGBColor(0x8B, 0x94, 0xA8)
ACCENT = RGBColor(0x6E, 0xE7, 0xB7)
CYAN   = RGBColor(0x67, 0xE8, 0xF9)
WARN   = RGBColor(0xFB, 0xBF, 0x24)
BAD    = RGBColor(0xF8, 0x71, 0x71)

SANS = "Calibri"
MONO = "Consolas"


# ----- low-level helpers -----------------------------------------------------

def fill(shape, rgb: RGBColor) -> None:
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb


def stroke(shape, rgb: RGBColor, weight_pt: float = 1.0) -> None:
    shape.line.color.rgb = rgb
    shape.line.width = Pt(weight_pt)


def no_stroke(shape) -> None:
    shape.line.fill.background()


def set_bg(slide, rgb: RGBColor) -> None:
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    fill(bg, rgb)
    no_stroke(bg)
    bg.shadow.inherit = False


def text(slide, x, y, w, h, content, *,
         font=SANS, size=16, color=INK, bold=False,
         tracking=0, align=PP_ALIGN.LEFT, italic=False) -> None:
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = content
    r.font.name = font
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    r.font.italic = italic


def panel(slide, x, y, w, h, *, fill_rgb=PANEL, accent: RGBColor | None = None) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    box.adjustments[0] = 0.06
    fill(box, fill_rgb)
    stroke(box, BORDER, 0.75)
    if accent is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, Emu(40_000), h)
        fill(bar, accent)
        no_stroke(bar)


def eyebrow(slide, x, y, w, content) -> None:
    text(slide, x, y, w, Inches(0.3),
         content.upper(), font=SANS, size=10, color=ACCENT, bold=True)


def kpi(slide, x, y, w, h, label: str, value: str, sub: str,
        accent: RGBColor = ACCENT) -> None:
    panel(slide, x, y, w, h, fill_rgb=PANEL2, accent=accent)
    text(slide, x + Inches(0.15), y + Inches(0.10), w - Inches(0.25), Inches(0.25),
         label.upper(), size=9, color=MUTED, bold=True)
    text(slide, x + Inches(0.15), y + Inches(0.32), w - Inches(0.25), Inches(0.55),
         value, font=MONO, size=22, color=INK, bold=True)
    text(slide, x + Inches(0.15), y + Inches(0.90), w - Inches(0.25), Inches(0.32),
         sub, size=10, color=MUTED)


# ----- presentation skeleton -------------------------------------------------

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
W, H = prs.slide_width, prs.slide_height


def new_slide():
    s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    set_bg(s, BG)
    # footer
    text(s, Inches(0.55), H - Inches(0.42),
         Inches(8), Inches(0.3),
         "Wasureru Keiretsu  ·  Liquid AI × AMD Tokyo Hackathon  ·  June 2026",
         size=9, color=MUTED)
    text(s, W - Inches(2.5), H - Inches(0.42),
         Inches(2), Inches(0.3),
         "LFM2.5-VL · LEAP · on-device",
         size=9, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


# ----- Slide 1: title + claim ------------------------------------------------

s1 = new_slide()

# subtle gradient strip top-left to evoke hero
strip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(0.06))
fill(strip, ACCENT); no_stroke(strip)

eyebrow(s1, Inches(0.6), Inches(0.85), Inches(10),
        "Liquid AI × AMD Tokyo Hackathon · June 2026")

text(s1, Inches(0.6), Inches(1.25), Inches(11.5), Inches(1.6),
     "Removing data ≠ removing knowledge.",
     size=54, color=INK, bold=True)

text(s1, Inches(0.6), Inches(3.35), Inches(11), Inches(1.6),
     "A supplier-data revocation audit for shared-spec keiretsu manufacturing. "
     "A 15-category defect classifier trained on two near-duplicate suppliers; "
     "targeted unlearning removes one; three audits measure what is actually "
     "left behind. LFM2.5-VL via LEAP signs the certificate.",
     size=18, color=INK2)

# accent claim chip
chip = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                           Inches(0.6), Inches(5.4), Inches(9.7), Inches(0.65))
chip.adjustments[0] = 0.30
fill(chip, RGBColor(0x10, 0x2A, 0x22)); stroke(chip, ACCENT, 0.75)
text(s1, Inches(0.85), Inches(5.50), Inches(9.5), Inches(0.45),
     "When two suppliers ship near-duplicate data, deleting one leaks through the other.",
     size=14, color=ACCENT, bold=True)

text(s1, Inches(0.6), Inches(6.30), Inches(11), Inches(0.4),
     "wasureru_keiretsu  ·  solo team  ·  zero network calls at inference",
     font=MONO, size=11, color=MUTED)


# ----- Slide 2: the problem --------------------------------------------------

s2 = new_slide()
eyebrow(s2, Inches(0.6), Inches(0.55), Inches(8), "The keiretsu problem")
text(s2, Inches(0.6), Inches(0.85), Inches(12), Inches(0.6),
     "Tier-2 suppliers ship the same part. The model sees near-duplicates.",
     size=30, color=INK, bold=True)
text(s2, Inches(0.6), Inches(1.55), Inches(12), Inches(0.8),
     "When a contract revokes supplier A, A's images are statistically near-identical "
     "to B's. \"Delete A and retrain\" leaves the same knowledge encoded in the retained set.",
     size=14, color=MUTED)

# A and B paired cards
cw, ch = Inches(5.7), Inches(2.0)
ax, ay = Inches(0.6), Inches(2.8)
bx, by = Inches(7.0), Inches(2.8)

panel(s2, ax, ay, cw, ch, accent=ACCENT)
text(s2, ax + Inches(0.25), ay + Inches(0.18), Inches(2.5), Inches(0.3),
     "SUPPLIER A", size=10, color=ACCENT, bold=True)
text(s2, ax + Inches(0.25), ay + Inches(0.55), cw - Inches(0.5), Inches(0.4),
     "Original images", size=16, color=INK, bold=True)
text(s2, ax + Inches(0.25), ay + Inches(1.00), cw - Inches(0.5), Inches(1.0),
     "Clean camera, baseline preprocessing. The reference stream that "
     "gets contractually revoked.",
     size=13, color=MUTED)

panel(s2, bx, by, cw, ch, accent=CYAN)
text(s2, bx + Inches(0.25), by + Inches(0.18), Inches(2.5), Inches(0.3),
     "SUPPLIER B", size=10, color=CYAN, bold=True)
text(s2, bx + Inches(0.25), by + Inches(0.55), cw - Inches(0.5), Inches(0.4),
     "Augmented images", size=16, color=INK, bold=True)
text(s2, bx + Inches(0.25), by + Inches(1.00), cw - Inches(0.5), Inches(1.0),
     "Rotation · brightness shift · Gaussian noise · slight crop. "
     "Visually near-identical to A. Statistically a different stream.",
     size=13, color=MUTED)

# wide takeaway callout
ty = Inches(5.10)
panel(s2, Inches(0.6), ty, Inches(12.1), Inches(1.55), fill_rgb=PANEL, accent=WARN)
text(s2, Inches(0.95), ty + Inches(0.18), Inches(0.6), Inches(1.0),
     "≠", font=MONO, size=38, color=WARN, bold=True)
text(s2, Inches(1.65), ty + Inches(0.25), Inches(10.7), Inches(0.4),
     "Deleting A teaches the model nothing new.",
     size=16, color=INK, bold=True)
text(s2, Inches(1.65), ty + Inches(0.62), Inches(10.7), Inches(0.85),
     "Because A and B are near-duplicate, anything the model learned from A "
     "is still encoded in B's features. Naive deletion does not move the needle — "
     "it just shifts where the same knowledge lives.",
     size=12, color=MUTED)


# ----- Slide 3: system + three audits ---------------------------------------

s3 = new_slide()
eyebrow(s3, Inches(0.6), Inches(0.55), Inches(8), "The system")
text(s3, Inches(0.6), Inches(0.85), Inches(12), Inches(0.6),
     "Two layers, three signals, one audit chain.",
     size=30, color=INK, bold=True)
text(s3, Inches(0.6), Inches(1.55), Inches(12), Inches(0.55),
     "A small ResNet18 classifier is the part that gets trained, unlearned, "
     "and audited. LFM2.5-VL via LEAP writes the certificate.",
     size=14, color=MUTED)

# pipeline strip
py = Inches(2.4)
pipe_h = Inches(0.95)
pipe_w = Inches(2.25)
pipe_gap = Inches(0.20)
labels = [
    ("STEP 1 · DATA",   "MVTec metal_nut + 14 others\n3,740 paired A/B images", ACCENT),
    ("STEP 2 · TRAIN",  "ResNet18 · 15-way head\non A ∪ B",                    None),
    ("STEP 3 · UNLEARN","NegGrad+ with KL anchor\non retained supplier",        CYAN),
    ("STEP 4 · AUDIT",  "MIA · similarity ·\nprediction-leakage",              None),
    ("STEP 5 · CERTIFY","LFM2.5-VL via LEAP\ndrafts the certificate",          ACCENT),
]
x = Inches(0.6)
for label, body, accent in labels:
    panel(s3, x, py, pipe_w, pipe_h, fill_rgb=PANEL2, accent=accent)
    text(s3, x + Inches(0.16), py + Inches(0.10), pipe_w - Inches(0.25), Inches(0.25),
         label, size=9, color=MUTED, bold=True)
    text(s3, x + Inches(0.16), py + Inches(0.35), pipe_w - Inches(0.25), Inches(0.55),
         body, size=11, color=INK)
    x += pipe_w + pipe_gap

# audits list, vertical
ay = Inches(3.85)
row_h = Inches(0.95)
gap = Inches(0.10)
audits = [
    ("01", "Loss-based MIA",
     "Per-sample CE loss on supplier members vs holdout, then ROC AUC.",
     "AUC < 0.55  →  contract-grade deletion"),
    ("02", "A ↔ B similarity",
     "Pair and centroid cosine over penultimate features.",
     "centroid cosine > 0.95  →  near-duplicate"),
    ("03", "Prediction leakage",
     "Conf-drop on B + prediction agreement after unlearning A.",
     "conf-drop ∈ [0.01, 0.15]  →  healthy unlearn"),
]
for num, title, body, metric in audits:
    panel(s3, Inches(0.6), ay, Inches(12.1), row_h, fill_rgb=PANEL2)
    text(s3, Inches(0.85), ay + Inches(0.30), Inches(0.45), Inches(0.5),
         num, font=MONO, size=20, color=MUTED, bold=True)
    text(s3, Inches(1.50), ay + Inches(0.18), Inches(4.0), Inches(0.35),
         title.upper(), size=10, color=ACCENT, bold=True)
    text(s3, Inches(1.50), ay + Inches(0.46), Inches(5.0), Inches(0.55),
         body, size=12, color=INK)
    # metric chip on right
    chip2 = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                Inches(7.0), ay + Inches(0.28), Inches(5.4), Inches(0.42))
    chip2.adjustments[0] = 0.35
    fill(chip2, RGBColor(0x0E, 0x14, 0x22)); stroke(chip2, BORDER, 0.5)
    text(s3, Inches(7.10), ay + Inches(0.33), Inches(5.2), Inches(0.35),
         metric, font=MONO, size=11, color=INK)
    ay += row_h + gap


# ----- Slide 4: results ------------------------------------------------------

s4 = new_slide()
eyebrow(s4, Inches(0.6), Inches(0.55), Inches(8), "Results — 15-category MVTec run")
text(s4, Inches(0.6), Inches(0.85), Inches(12), Inches(0.6),
     "What we measured on the Ryzen AI 5 PRO 340.",
     size=30, color=INK, bold=True)
text(s4, Inches(0.6), Inches(1.55), Inches(12), Inches(0.55),
     "7,480 paired A+B training images across all MVTec categories. "
     "Lenovo ThinkPad · AMD Ryzen AI 5 PRO 340 (6c/12t Zen 5, 50 TOPS XDNA NPU).",
     size=14, color=MUTED)

# KPI row
kpi_w = Inches(2.95)
kpi_h = Inches(1.4)
kx = Inches(0.6)
ky = Inches(2.45)
gap_x = Inches(0.10)
kpis = [
    ("MIA AUC · supplier A baseline", "0.490",
     "loss-based MIA washes out at this scale", ACCENT),
    ("Centroid cosine A ↔ B", "0.999",
     "A and B centroids are indistinguishable", CYAN),
    ("Leakage verdict", "healthy_unlearn",
     "conf-drop +10.2% · agreement_B = 0.86", ACCENT),
    ("Audit chain", "SHA-256",
     "appended to data/audit.log", CYAN),
]
for label, val, sub, accent in kpis:
    kpi(s4, kx, ky, kpi_w, kpi_h, label, val, sub, accent=accent)
    kx += kpi_w + gap_x

# Two-up: certificate excerpt + multimodal A/B
left_x = Inches(0.6)
right_x = Inches(7.0)
right_w = Inches(5.7)
left_w = Inches(6.3)
top_y = Inches(4.05)
box_h = Inches(2.65)

# Certificate panel
panel(s4, left_x, top_y, left_w, box_h, fill_rgb=PANEL)
text(s4, left_x + Inches(0.25), top_y + Inches(0.18), left_w - Inches(0.5), Inches(0.3),
     "LFM-GENERATED CERTIFICATE (excerpt)",
     size=10, color=ACCENT, bold=True)
cert_lines = (
    "**Supplier Data Revocation Certificate**\n"
    "Date: 2026-06-07\n"
    "Target Supplier: A\n"
    "Model hash:  cf9b310a8a3b5ab8...  →  beac621b3a79d1ba...\n"
    "MIA AUC:     0.490 → 0.484\n"
    "Conf-drop on B: 0.102   ·   agreement_B: 0.86\n"
    "Verdict: Healthy Unlearn\n\n"
    "(produced by LFM2.5-VL-1.6B-Q4_0 via LEAP/llama-cpp-python)"
)
text(s4, left_x + Inches(0.25), top_y + Inches(0.55), left_w - Inches(0.5), box_h - Inches(0.7),
     cert_lines, font=MONO, size=10.5, color=INK2)

# Multimodal panel
panel(s4, right_x, top_y, right_w, box_h, fill_rgb=PANEL)
text(s4, right_x + Inches(0.25), top_y + Inches(0.18), right_w - Inches(0.5), Inches(0.3),
     "MULTIMODAL A vs B (same source image)",
     size=10, color=CYAN, bold=True)
mm_lines = (
    "[A] data/supplier_A/metal_nut/good_016.png\n"
    "  → \"The image shows a metal_nut part with a metallic "
    "surface and a cylindrical shape, featuring a central hole "
    "and a threaded edge.\"\n\n"
    "[B] data/supplier_B/metal_nut/good_016.png\n"
    "  → \"The image shows a metal_nut part, which is a metallic "
    "nut used in various mechanical assemblies.\"\n\n"
    "Interchangeable → near-duplicate to the LFM."
)
text(s4, right_x + Inches(0.25), top_y + Inches(0.55), right_w - Inches(0.5), box_h - Inches(0.7),
     mm_lines, font=MONO, size=10, color=INK2)


# ----- save -----------------------------------------------------------------

prs.save(str(OUT_PATH))
print(f"saved -> {OUT_PATH}")
