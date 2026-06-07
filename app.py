"""Gradio UI for the supplier revocation audit demo.

Flow:
  1. Baseline KPIs: MIA AUC + A/B similarity on the trained model.
  2. Pick a supplier to revoke, run the targeted unlearner.
  3. Re-run the three audits and have LFM2.5-VL (via local LEAP bundle)
     draft the compliance certificate.
  4. Side-panel: multimodal A-vs-B description from the same LFM.

Launch:
    python app.py
"""
from __future__ import annotations

import os

# Demo budget — set BEFORE importing audit/unlearn so audit/_demo.py and
# unlearn.unlearn pick these up at module load. With these the full live
# flow (baseline → revocation → describe → certificate) fits well under
# the 3-min judging slot on the 8 GB dev laptop:
#   baseline   ~ 35 s   (MIA A + MIA B + similarity, all at N=32)
#   revocation ~ 80 s   (MIA before + unlearn N=48/1ep + MIA after + leakage + sim + cert)
#   describe   ~  6 s   (LFM2.5-VL multimodal call)
# Both `baseline` and `revoke("A")` are pre-warmed at startup, so the
# button clicks themselves return from cache instantly.
os.environ.setdefault("WASURERU_DEMO_N", "32")
os.environ.setdefault("WASURERU_UNLEARN_N", "48")
os.environ.setdefault("WASURERU_UNLEARN_EPOCHS", "1")

import threading
import time
from pathlib import Path

import gradio as gr

from audit.describe import describe_pair
from audit.leakage import run_leakage
from audit.similarity import run_similarity
from narrator.lfm_narrator import Narrator
from store import RevocationEntry, append_audit, dir_hash, file_hash, now_iso
from unlearn.train_base import CKPT as BASE_CKPT
from unlearn.unlearn import unlearn as run_unlearn
from unlearn.verify_mia import run_mia

ROOT = Path(__file__).parent
DATA = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

_narrator: Narrator | None = None
_baseline_html: str | None = None
_baseline_secs: float | None = None
_revoke_cache: dict[str, tuple[str, str, float]] = {}  # target -> (summary, cert, secs)
_cache_lock = threading.Lock()
# Per-target re-entry guard so multiple concurrent /api/revoke calls
# coalesce onto a single in-flight unlearn instead of racing each other.
_revoke_locks: dict[str, threading.Lock] = {"A": threading.Lock(), "B": threading.Lock()}


def _get_narrator() -> Narrator:
    global _narrator
    if _narrator is None:
        _narrator = Narrator()
    return _narrator


def _prefetch_baseline() -> None:
    """Compute the baseline HTML once at startup so the live click is instant."""
    global _baseline_html, _baseline_secs
    if not BASE_CKPT.exists():
        return
    t0 = time.time()
    try:
        html = baseline(include_cache_tag=False)
    except Exception as e:  # noqa: BLE001
        print(f"[prefetch baseline] failed: {e}")
        return
    with _cache_lock:
        _baseline_html = html
        _baseline_secs = time.time() - t0
    print(f"[prefetch baseline] cached in {_baseline_secs:.1f}s")


def _prefetch_revoke(target: str = "A") -> None:
    """Pre-run revocation for the demo's default target so the click is instant."""
    if not BASE_CKPT.exists():
        return
    t0 = time.time()
    try:
        summary, cert = revoke(target, include_cache_tag=False)
    except Exception as e:  # noqa: BLE001
        print(f"[prefetch revoke {target}] failed: {e}")
        return
    secs = time.time() - t0
    with _cache_lock:
        _revoke_cache[target.upper()] = (summary, cert, secs)
    print(f"[prefetch revoke {target}] cached in {secs:.1f}s")


def _verdict_tone(verdict: str) -> str:
    if verdict in ("contract_grade_deletion", "healthy_unlearn"):
        return "ok"
    if verdict in ("over_forgetting", "suspicious_no_change"):
        return "warn"
    return "bad"


def _kpi_card(label: str, value: str, sub: str = "", tone: str = "neutral") -> str:
    return (
        f"<div class='kpi kpi-{tone}'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"<div class='kpi-sub'>{sub}</div>"
        f"</div>"
    )


def baseline(include_cache_tag: bool = True) -> str:
    global _baseline_html
    if include_cache_tag:
        with _cache_lock:
            cached = _baseline_html
        if cached is not None:
            secs = f"{_baseline_secs:.1f}s" if _baseline_secs else "—"
            return (
                cached
                + f"<div class='hash-strip'><span class='hash-tag'>cached</span>"
                  f"pre-computed at app startup in {secs}</div>"
            )
    if not BASE_CKPT.exists():
        return (
            "<div class='warn-banner'>"
            "<code>checkpoints/base.pt</code> not found. "
            "Run <code>python -m unlearn.train_base</code> first."
            "</div>"
        )
    mia_a = run_mia("A", BASE_CKPT)
    mia_b = run_mia("B", BASE_CKPT)
    sim = run_similarity(BASE_CKPT)
    pair = sim.get("mean_pair_cosine")
    pair_s = f"{pair:.3f}" if pair is not None else "n/a"
    cards = (
        _kpi_card(
            "MIA AUC — supplier A",
            f"{mia_a['mia_auc']:.3f}",
            mia_a["verdict"].replace("_", " "),
            tone=_verdict_tone(mia_a["verdict"]),
        )
        + _kpi_card(
            "MIA AUC — supplier B",
            f"{mia_b['mia_auc']:.3f}",
            mia_b["verdict"].replace("_", " "),
            tone=_verdict_tone(mia_b["verdict"]),
        )
        + _kpi_card(
            "Pair-cosine A ↔ B",
            pair_s,
            "per-source near-duplicate signal",
            tone="neutral",
        )
        + _kpi_card(
            "Centroid cosine A ↔ B",
            f"{sim['centroid_cosine_A_vs_B']:.3f}",
            "supplier-level overlap",
            tone="neutral",
        )
    )
    return f"<div class='kpi-grid'>{cards}</div>"


def revoke(target: str, include_cache_tag: bool = True) -> tuple[str, str]:
    target = target.upper()
    # Coalesce concurrent calls onto a single in-flight unlearn.
    with _revoke_locks.setdefault(target, threading.Lock()):
        if include_cache_tag:
            with _cache_lock:
                cached = _revoke_cache.get(target)
            if cached is not None:
                summary, cert, secs = cached
                tag = (
                    f"<div class='hash-strip'><span class='hash-tag'>cached</span>"
                    f"unlearn + audits pre-run at startup in {secs:.1f}s</div>"
                )
                return summary + tag, cert
        if not BASE_CKPT.exists():
            return (
                "<div class='warn-banner'><code>checkpoints/base.pt</code> not found.</div>",
                "",
            )
        return _revoke_inner(target)


def _revoke_inner(target: str) -> tuple[str, str]:
    t0 = time.time()
    before_mia = run_mia(target, BASE_CKPT)
    model_hash_before = file_hash(BASE_CKPT)
    dataset_hash_before = dir_hash(DATA / "supplier_A", DATA / "supplier_B")

    unlearned_ckpt = run_unlearn(target)

    after_mia = run_mia(target, unlearned_ckpt)
    leakage = run_leakage(BASE_CKPT, unlearned_ckpt)
    sim_after = run_similarity(unlearned_ckpt)

    model_hash_after = file_hash(unlearned_ckpt)
    retained = "supplier_B" if target.upper() == "A" else "supplier_A"
    dataset_hash_after = dir_hash(DATA / retained)

    entry = RevocationEntry(
        action="revoke_supplier",
        target=target.upper(),
        model_hash_before=model_hash_before,
        model_hash_after=model_hash_after,
        dataset_hash_before=dataset_hash_before,
        dataset_hash_after=dataset_hash_after,
        mia_auc_before=before_mia["mia_auc"],
        mia_auc_after=after_mia["mia_auc"],
        verdict=after_mia["verdict"],
        timestamp=now_iso(),
    )
    append_audit(entry)

    audit_for_cert = dict(entry.__dict__)
    audit_for_cert["leakage"] = leakage
    audit_for_cert["pair_cosine_after"] = sim_after.get("mean_pair_cosine")
    cert = _get_narrator().certify(audit_for_cert)

    pair_after = sim_after.get("mean_pair_cosine")
    pair_after_s = f"{pair_after:.3f}" if pair_after is not None else "n/a"

    auc_delta = after_mia["mia_auc"] - before_mia["mia_auc"]
    cards = (
        _kpi_card(
            f"MIA AUC — supplier {target.upper()}",
            f"{before_mia['mia_auc']:.3f} → {after_mia['mia_auc']:.3f}",
            f"Δ {auc_delta:+.3f}  ·  {after_mia['verdict'].replace('_', ' ')}",
            tone=_verdict_tone(after_mia["verdict"]),
        )
        + _kpi_card(
            "Conf drop on supplier B",
            f"{leakage['conf_drop_on_supplier_B']:+.3f}",
            f"agreement_B = {leakage['pred_agreement_on_supplier_B']:.2f}",
            tone=_verdict_tone(leakage["verdict"]),
        )
        + _kpi_card(
            "Leakage verdict",
            leakage["verdict"].replace("_", " "),
            f"holdout agreement = {leakage['pred_agreement_on_holdout']:.2f}",
            tone=_verdict_tone(leakage["verdict"]),
        )
        + _kpi_card(
            "Pair cosine after",
            pair_after_s,
            f"model hash {model_hash_after[:10]}…",
            tone="neutral",
        )
    )
    summary = (
        f"<div class='kpi-grid'>{cards}</div>"
        f"<div class='hash-strip'>"
        f"<span class='hash-tag'>model</span> "
        f"<code>{model_hash_before[:16]}…</code> "
        f"<span class='hash-arrow'>→</span> "
        f"<code>{model_hash_after[:16]}…</code>"
        f"</div>"
    )
    with _cache_lock:
        _revoke_cache[target.upper()] = (summary, cert, time.time() - t0)
    return summary, cert


def describe(category: str) -> tuple[str, str | None, str | None]:
    out = describe_pair(category)
    text = (
        f"<div class='desc-pair'>"
        f"<div class='desc-col'>"
        f"<div class='desc-tag'>Supplier A</div>"
        f"<div class='desc-quote'>{out['supplier_A_description']}</div>"
        f"<div class='desc-path'>{out['supplier_A_image']}</div>"
        f"</div>"
        f"<div class='desc-col'>"
        f"<div class='desc-tag desc-tag-b'>Supplier B</div>"
        f"<div class='desc-quote'>{out['supplier_B_description']}</div>"
        f"<div class='desc-path'>{out['supplier_B_image']}</div>"
        f"</div>"
        f"</div>"
        f"<div class='desc-judgement'>{out['human_judgement']}</div>"
    )
    return text, str(ROOT / out["supplier_A_image"]), str(ROOT / out["supplier_B_image"])


CSS = """
:root {
  --bg: #0b0f17;
  --panel: #121826;
  --panel-2: #182033;
  --ink: #e6edf7;
  --muted: #8b94a8;
  --accent: #6ee7b7;
  --accent-2: #67e8f9;
  --warn: #fbbf24;
  --bad: #f87171;
  --border: #1f2a3d;
  --code-bg: #0e1422;
}

.gradio-container, body, .main {
  background: var(--bg) !important;
  color: var(--ink) !important;
  font-family: 'Inter', ui-sans-serif, system-ui, sans-serif !important;
  max-width: 1240px !important;
}

/* Hard-override Gradio's block/group/form backgrounds so our panels read dark. */
.gradio-container .block,
.gradio-container .form,
.gradio-container .gr-block,
.gradio-container .gr-group,
.gradio-container .gr-form,
.gradio-container .gr-panel,
.gradio-container .panel,
.gradio-container .wrap,
.gradio-container .gr-box {
  background: var(--panel) !important;
  border-color: var(--border) !important;
  color: var(--ink) !important;
}

/* Inputs / textarea / select / radio */
.gradio-container textarea,
.gradio-container input,
.gradio-container select,
.gradio-container .gr-input,
.gradio-container .gr-text-input,
.gradio-container .secondary-wrap,
.gradio-container .wrap-inner {
  background: var(--code-bg) !important;
  color: var(--ink) !important;
  border-color: var(--border) !important;
}

/* Labels and helper text */
.gradio-container label,
.gradio-container .label,
.gradio-container .gr-label,
.gradio-container .gr-text {
  color: var(--ink) !important;
}

/* Section-title bar used inside our gr.HTML panels */
.section-title {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 14px;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: var(--ink) !important;
  margin: 0 0 6px 0;
}
.section-num {
  display: inline-flex;
  width: 22px; height: 22px;
  border-radius: 6px;
  background: rgba(110,231,183,0.15);
  color: var(--accent);
  font-size: 12px;
  font-weight: 700;
  align-items: center;
  justify-content: center;
}
.section-hint {
  color: var(--muted) !important;
  font-size: 13px;
  margin: 0 0 12px 0;
}

.hero {
  padding: 28px 28px 22px 28px;
  border-radius: 18px;
  border: 1px solid var(--border);
  background:
    radial-gradient(900px 240px at 0% 0%, rgba(110,231,183,0.10), transparent 60%),
    radial-gradient(800px 220px at 100% 0%, rgba(103,232,249,0.08), transparent 60%),
    linear-gradient(180deg, #0f1626 0%, #0b101a 100%);
  margin-bottom: 18px;
}
.hero-eyebrow {
  font-size: 12px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--accent);
  font-weight: 600;
  margin-bottom: 10px;
}
.hero-title {
  font-size: 34px;
  font-weight: 700;
  margin: 0 0 6px 0;
  color: var(--ink);
  letter-spacing: -0.01em;
}
.hero-sub {
  font-size: 15px;
  color: var(--muted);
  margin: 0 0 14px 0;
  max-width: 720px;
}
.hero-claim {
  display: inline-block;
  background: rgba(110,231,183,0.08);
  border: 1px solid rgba(110,231,183,0.25);
  color: var(--accent);
  padding: 8px 12px;
  border-radius: 10px;
  font-size: 13px;
  font-weight: 500;
}

.panel {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px;
}
.panel h3, .panel h2 {
  margin-top: 0;
  font-size: 15px;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: var(--ink);
}
.panel .panel-hint {
  color: var(--muted);
  font-size: 13px;
  margin-top: -4px;
  margin-bottom: 10px;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin-top: 6px;
}
.kpi {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-left: 3px solid var(--muted);
  border-radius: 10px;
  padding: 12px 14px;
}
.kpi-ok    { border-left-color: var(--accent); }
.kpi-warn  { border-left-color: var(--warn); }
.kpi-bad   { border-left-color: var(--bad); }
.kpi-neutral { border-left-color: var(--accent-2); }
.kpi-label {
  font-size: 11px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.10em;
  font-weight: 600;
}
.kpi-value {
  font-size: 22px;
  font-weight: 700;
  margin-top: 4px;
  color: var(--ink);
  font-feature-settings: "tnum" 1;
}
.kpi-sub {
  font-size: 12px;
  color: var(--muted);
  margin-top: 2px;
}

.hash-strip {
  margin-top: 14px;
  padding: 10px 12px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  font-size: 12px;
  color: var(--muted);
  display: flex;
  gap: 10px;
  align-items: center;
  flex-wrap: wrap;
}
.hash-tag {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent);
  padding: 2px 6px;
  background: rgba(110,231,183,0.10);
  border-radius: 4px;
}
.hash-arrow { color: var(--muted); }
.hash-strip code {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 2px 6px;
  font-size: 12px;
  color: var(--ink);
}

.warn-banner {
  background: rgba(251,191,36,0.10);
  border: 1px solid rgba(251,191,36,0.30);
  color: #fcd34d;
  padding: 12px 14px;
  border-radius: 10px;
  font-size: 14px;
}
.warn-banner code {
  background: rgba(0,0,0,0.30);
  padding: 1px 6px;
  border-radius: 4px;
}

.desc-pair {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-top: 6px;
}
.desc-col {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px;
}
.desc-tag {
  display: inline-block;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  padding: 3px 8px;
  border-radius: 4px;
  background: rgba(110,231,183,0.12);
  color: var(--accent);
  margin-bottom: 8px;
}
.desc-tag-b {
  background: rgba(103,232,249,0.12);
  color: var(--accent-2);
}
.desc-quote {
  font-size: 14px;
  color: var(--ink);
  line-height: 1.5;
}
.desc-path {
  margin-top: 8px;
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-size: 11px;
  color: var(--muted);
}
.desc-judgement {
  margin-top: 10px;
  padding: 10px 12px;
  border-left: 3px solid var(--accent);
  background: var(--panel-2);
  border-radius: 4px;
  font-size: 13px;
  color: var(--muted);
  font-style: italic;
}

#cert textarea {
  background: var(--code-bg) !important;
  color: var(--ink) !important;
  font-family: 'JetBrains Mono', ui-monospace, monospace !important;
  font-size: 12.5px !important;
  line-height: 1.55 !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}

button.primary, button.gr-button-primary, .gr-button-primary {
  background: linear-gradient(180deg, #34d399 0%, #10b981 100%) !important;
  color: #0b0f17 !important;
  border: 0 !important;
  font-weight: 700 !important;
  letter-spacing: 0.02em !important;
}

.footer-note {
  margin-top: 20px;
  font-size: 12px;
  color: var(--muted);
  text-align: center;
  padding: 14px;
  border-top: 1px solid var(--border);
}
.footer-note code {
  background: var(--code-bg);
  padding: 1px 6px;
  border-radius: 4px;
  color: var(--ink);
}

/* Hide Gradio's own footer chrome ("Built with Gradio", Settings). */
footer { display: none !important; }
"""

HERO = """
<div class="hero">
  <div class="hero-eyebrow">Liquid AI × AMD Tokyo Hackathon · June 2026</div>
  <h1 class="hero-title">Wasureru Keiretsu</h1>
  <p class="hero-sub">
    Supplier-data revocation audit for shared-spec keiretsu manufacturing.
    A 15-category defect classifier is trained on two suppliers that produce
    near-duplicate images of the same parts. Targeted unlearning removes
    one supplier; three audits — MIA, A↔B similarity, and prediction-leakage —
    measure what's actually left behind. LFM2.5-VL on LEAP signs the certificate.
  </p>
  <span class="hero-claim">
    Removing data does not necessarily remove knowledge when near-duplicate samples remain.
  </span>
</div>
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    secondary_hue=gr.themes.colors.cyan,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#0b0f17",
    body_text_color="#e6edf7",
    body_text_color_subdued="#8b94a8",
    background_fill_primary="#121826",
    background_fill_secondary="#182033",
    block_background_fill="#121826",
    block_border_color="#1f2a3d",
    block_border_width="1px",
    block_radius="14px",
    block_label_background_fill="#121826",
    block_label_text_color="#8b94a8",
    block_title_text_color="#e6edf7",
    border_color_primary="#1f2a3d",
    border_color_accent="#1f2a3d",
    input_background_fill="#0e1422",
    input_border_color="#1f2a3d",
    input_placeholder_color="#8b94a8",
    button_primary_background_fill="#10b981",
    button_primary_background_fill_hover="#34d399",
    button_primary_text_color="#0b0f17",
    button_secondary_background_fill="#1a2436",
    button_secondary_background_fill_hover="#243049",
    button_secondary_text_color="#e6edf7",
    color_accent="#6ee7b7",
    color_accent_soft="#0e1422",
)


def _sec(num: str, title: str, hint: str) -> str:
    return (
        f"<div class='section-title'>"
        f"<span class='section-num'>{num}</span>{title}"
        f"</div>"
        f"<div class='section-hint'>{hint}</div>"
    )


with gr.Blocks(title="Wasureru Keiretsu", theme=THEME) as demo:
    # Inject CSS inline so the dark palette also applies when this Blocks is
    # mounted under FastAPI at /demo (mount_gradio_app does not forward css=).
    gr.HTML(f"<style>{CSS}</style>")
    gr.HTML(HERO)

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group():
                gr.HTML(_sec(
                    "1", "Baseline audit",
                    "Reference KPIs on the trained model — run before any unlearning.",
                ))
                base_box = gr.HTML()
                gr.Button("Run baseline", variant="secondary").click(
                    baseline, outputs=base_box
                )

        with gr.Column(scale=1):
            with gr.Group():
                gr.HTML(_sec(
                    "2", "Revoke supplier",
                    "Targeted NegGrad+ with a KL anchor on the retained supplier; "
                    "re-runs all three audits after.",
                ))
                target = gr.Radio(["A", "B"], value="A", label="Target supplier")
                run_btn = gr.Button("Execute revocation", variant="primary")
                summary = gr.HTML()

    with gr.Group():
        gr.HTML(_sec(
            "3", "Compliance certificate · LFM2.5-VL via LEAP",
            "Generated on-device from the audit chain entry. "
            "Unset <code>WASURERU_NARRATOR_FAKE</code> to use the real LFM.",
        ))
        cert = gr.Textbox(lines=18, elem_id="cert", show_label=False)
    run_btn.click(revoke, inputs=target, outputs=[summary, cert])

    with gr.Group():
        gr.HTML(_sec(
            "4", "Multimodal A vs B · human-judgement panel",
            "LFM2.5-VL describes one image from each supplier of the same part. "
            "If the descriptions are interchangeable, A and B are near-duplicates "
            "from the model's perspective.",
        ))
        with gr.Row():
            category = gr.Dropdown(
                CATEGORIES, value="metal_nut", label="MVTec category",
            )
            describe_btn = gr.Button("Describe A vs B")
        with gr.Row():
            a_img = gr.Image(show_label=False, height=240, container=False)
            b_img = gr.Image(show_label=False, height=240, container=False)
        describe_text = gr.HTML()
        describe_btn.click(
            describe, inputs=category, outputs=[describe_text, a_img, b_img]
        )

    gr.HTML(
        "<div class='footer-note'>"
        "Audit chain · SHA-256 over <code>{model || dataset || supplier || audits}</code> · "
        "appended to <code>data/audit.log</code> · replay with "
        "<code>python verify_audit.py</code>"
        "</div>"
    )


def _warmup() -> None:
    _prefetch_baseline()
    _prefetch_revoke("A")


# ---------------------------------------------------------------------------
# FastAPI host: serves the static showcase site at /, mounts the Gradio
# demo at /demo, and exposes JSON endpoints under /api so the homepage can
# call into the same Python process and render live KPIs inline.
# ---------------------------------------------------------------------------

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

api = FastAPI(title="Wasureru Keiretsu")


class RevokeBody(BaseModel):
    target: str = "A"


class DescribeBody(BaseModel):
    category: str = "metal_nut"

WEB = ROOT / "web"


@api.get("/", include_in_schema=False)
def _root():
    return FileResponse(WEB / "index.html")


@api.get("/styles.css", include_in_schema=False)
def _styles():
    return FileResponse(WEB / "styles.css", media_type="text/css")


# /data lets the website show real supplier images by file path
api.mount("/data", StaticFiles(directory=str(DATA)), name="data")


@api.get("/api/state")
def api_state():
    with _cache_lock:
        return {
            "base_ckpt": BASE_CKPT.exists(),
            "baseline_cached": _baseline_html is not None,
            "baseline_secs": _baseline_secs,
            "revoke_cached": list(_revoke_cache.keys()),
            "revoke_secs": {k: v[2] for k, v in _revoke_cache.items()},
        }


@api.post("/api/baseline")
def api_baseline():
    if not BASE_CKPT.exists():
        raise HTTPException(409, "checkpoints/base.pt not found")
    return {"html": baseline()}


@api.post("/api/revoke")
def api_revoke(body: RevokeBody):
    target = body.target.upper()
    if target not in ("A", "B"):
        raise HTTPException(400, "target must be A or B")
    if not BASE_CKPT.exists():
        raise HTTPException(409, "checkpoints/base.pt not found")
    summary, cert = revoke(target)
    return {"summary": summary, "cert": cert, "target": target}


def _rel_url(p: str | None) -> str | None:
    if not p:
        return None
    rel = Path(p).resolve().relative_to(ROOT).as_posix()
    return "/" + rel


@api.post("/api/describe")
def api_describe(body: DescribeBody):
    if body.category not in CATEGORIES:
        raise HTTPException(400, f"category must be one of {CATEGORIES}")
    text, a_image, b_image = describe(body.category)
    return {
        "text": text,
        "a_image": _rel_url(a_image),
        "b_image": _rel_url(b_image),
        "category": body.category,
    }


api = gr.mount_gradio_app(api, demo, path="/demo")


if __name__ == "__main__":
    import uvicorn
    threading.Thread(target=_warmup, daemon=True).start()
    uvicorn.run(api, host="127.0.0.1", port=7860, log_level="warning")
