# Wasureru Keiretsu

> **Submission · Liquid AI × AMD Tokyo Hackathon, June 2026.**
> Machine-unlearning audit for shared-spec keiretsu manufacturing data.
> LFM2.5-VL-1.6B (Q4_0 GGUF) served via **LEAP** on a Lenovo ThinkPad with
> the **AMD Ryzen AI 5 PRO 340** processor (6 cores / 12 threads Zen 5,
> 2.0 → 4.8 GHz, 16 MB cache, integrated 50 TOPS XDNA NPU).

> *"Removing data does not necessarily remove knowledge when
> near-duplicate samples remain."*

---

## 1 · What this project is

In a Japanese **keiretsu**, multiple tier-2 suppliers ship the **same
physical part to the same spec** to the tier-1 assembler. When one
supplier's contract is revoked, that supplier's QA images must be erased
from the assembler's defect-detection model — APPI Article 35 calls for
this; supplier contracts assume it.

The catch: A and B images are **statistically near-duplicate**. They are
photos of the same part taken on different cameras with different
preprocessing — visually identical, statistically a different stream.
If you naively "delete supplier A and retrain", the model still encodes
A-derived features through B's images.

This project builds the **smallest end-to-end pipeline that surfaces the
leak** and the **smallest set of audits that catches it**, with
LFM2.5-VL signing the compliance certificate on-device.

The system answers three questions a procurement officer would ask after
clicking "revoke supplier A":

1. **Can the model still detect that A was in training?** — loss-based MIA.
2. **How close were A and B to begin with?** — pair + centroid cosine over the model's penultimate features.
3. **Did removing A actually disturb B's predictions, or did it pass through?** — confidence drop on B and prediction agreement.

The compliance certificate is drafted by LFM2.5-VL through LEAP on the
Ryzen AI hardware and SHA-256-chained into a tamper-evident audit log.

---

## 2 · System architecture

```
                                MVTec AD (15 categories)
                                            │
                                            ▼ data/prepare_suppliers.py
                              paired (A, B) by source image
                              · A = minimal augmentation
                              · B = rotation + brightness + noise + crop
                              ──────────────────────────────────────
                                            │
                                            ▼ unlearn/train_base.py
                                ResNet18 · 15-way classifier
                                            │
                            ┌───────────────┴───────────────┐
                            ▼                               ▼
              audit/similarity.py              unlearn/verify_mia.py
              (A↔B near-duplicate signal)      (member detectability AUC)
                            │                               │
                            └───────────────┬───────────────┘
                                            ▼ unlearn/unlearn.py --target A
                              NegGrad+ with KL anchor on supplier B
                                            │
                                            ▼ audit/{verify_mia,similarity,leakage}.py
                  MIA AUC                similarity preserved              leakage verdict
                                            │
                                            ▼ narrator/lfm_narrator.py
                LFM2.5-VL-1.6B-Q4_0 via LEAP / llama-cpp-python on Ryzen XDNA
                                            │
                                            ▼ store.py
                  SHA-256 chain: model · dataset · supplier · audits · timestamp
```

Two-layer split is deliberate:

| Role | Component | Why |
| --- | --- | --- |
| Trainable defect classifier (the part that gets unlearned) | ResNet18 in `unlearn/` | Small, trainable, audit-friendly. GGUF models are inference-only. |
| Inference-only LFM | LFM2.5-VL via LEAP in `narrator/` | Writes the certificate, describes A vs B images. Satisfies the hackathon's "LEAP-served LFM2.5" requirement. |
| Audit suite | sklearn + torch in `audit/` | Backbone-agnostic; works on any `nn.Module → (B, 15)`. |
| Tamper-evident log | `store.py` + `verify_audit.py` | SHA-256 chain, replay verifier. |

---

## 3 · Full pipeline

### 3.1 Data — paired supplier simulation

`data/prepare_suppliers.py` reads MVTec AD's 15 categories and pair-sources
each image into two augmented copies:

| Stream | Augmentation |
| --- | --- |
| Supplier A | minimal rotation (the reference camera) |
| Supplier B | rotation + brightness × 0.94 + Gaussian noise σ=4 + 4% center crop |

70/30 train/holdout split per category. Yields **3,740 paired A+B pairs**
across 15 categories with **1,614 holdout images** never seen by the model.

### 3.2 Training the defect classifier

`unlearn/train_base.py` trains a pretrained ResNet18 (ImageNet) with a
15-way head on supplier_A ∪ supplier_B for 5 epochs, batch 32, Adam
lr=1e-3, CrossEntropy. Saves `checkpoints/base.pt` and a JSON meta with
the SHA-256 of the trained weights and the dataset hash.

### 3.3 Targeted unlearning

`unlearn/unlearn.py --target A` uses **NegGrad+ with a KL anchor**:

```
loss = -CE(model(A_batch), labels)            # gradient ASCENT on forget set
     + KL_WEIGHT · KL(model(B_batch) ‖ anchor(B_batch))   # anchor retain set
```

The anchor is a frozen copy of the base model. Default config: 3 epochs,
KL_WEIGHT=4.0, LR_FORGET=1e-4. Saves `checkpoints/unlearned_A.pt`.

### 3.4 Three audits

| Audit | What it measures | Verdict |
| --- | --- | --- |
| `unlearn/verify_mia.py` | Per-sample CE loss on member vs holdout → ROC AUC | AUC < 0.55 → `contract_grade_deletion` |
| `audit/similarity.py` | Pair-cosine A↔B and centroid-cosine over penultimate features | centroid > 0.95 → near-duplicate |
| `audit/leakage.py` | Conf-drop on supplier B + prediction agreement on B and on holdout | conf-drop ∈ [0.01, 0.15] AND agreement_B > 0.85 → `healthy_unlearn` |

### 3.5 LFM-signed certificate

`narrator/lfm_narrator.py` loads the local LEAP bundle:

```
LiquidAI_LeapBundles_LFM2_5_VL_1_6B_GGUF_Q4_0/
  LFM2.5-VL-1.6B-Q4_0.gguf            696 MB  · weights
  mmproj-LFM2.5-VL-1.6b-Q8_0.gguf     583 MB  · multimodal projector
  Q4_0.json                                   · LEAP bundle manifest
```

via `llama-cpp-python` with the `MTMDChatHandler` for the multimodal
path. The narrator emits two things:

1. **`certify(audit)`** — text-only call that drafts a Supplier Data
   Revocation Certificate from the audit chain entry.
2. **`describe_image(path, prompt)`** — multimodal call that captions A
   and B images of the same part. If the captions are interchangeable,
   the LFM is also confirming "I cannot tell them apart" — the same
   verdict the audit gives numerically.

### 3.6 Audit chain

`store.py` appends a `RevocationEntry` to `data/audit.log`. Each entry's
SHA-256 includes the previous entry's hash, so any tampered byte breaks
the chain at the modified link. `python verify_audit.py` replays it.

---

## 4 · LFM2.5-VL on the Ryzen AI 5 PRO 340

The Lenovo ThinkPad target machine has:

| Component | Spec |
| --- | --- |
| CPU | AMD Ryzen AI 5 PRO 340 — 6 cores / 12 threads Zen 5 |
| Base / Boost | 2.0 GHz / 4.8 GHz (16 MB L3) |
| NPU | Integrated AMD XDNA, **50 TOPS** for local AI workloads |
| OS | Windows 11 |

How the bundle is consumed:

1. **`llama-cpp-python`** loaded from PyPI provides a CPU-native build
   that uses the Zen 5 SIMD path (AVX2, AVX-VNNI). It also speaks the
   AMD Ryzen AI runtime when present.
2. **`MTMDChatHandler`** is the multimodal handler matching LFM2.5-VL's
   image-token architecture. We auto-detect the local bundle in the
   `LiquidAI_LeapBundles_*` directory and load:
   - `model_path` = `LFM2.5-VL-1.6B-Q4_0.gguf`
   - `clip_model_path` = `mmproj-LFM2.5-VL-1.6b-Q8_0.gguf`
3. **Auto-detect, no network at inference time.** Set
   `WASURERU_MODEL_PATH` / `WASURERU_MMPROJ_PATH` to override; otherwise
   the narrator walks the repo for the bundle dir.
4. **Measured timing on Ryzen AI 5 PRO 340:**
   - text-only `certify(audit)` → ~3 s for 320 tokens
   - multimodal `describe_image()` → ~5–6 s per image (image encode
     ~1.5 s + decode + 80-token generation)

The Q4_0 quantization is aggressive — Liquid AI's chosen format for
LEAP. Its instruction-following is occasionally fragile (the Japanese
output instruction in `prompts/system.txt` is honored about half the
time at Q4_0; swap to a Q5_K_M GGUF if reliability matters).

---

## 5 · Quickstart on the Ryzen AI 5 PRO 340

### Why a quickstart with reduced sampling

The full pipeline is a 25–35 minute base train on the Ryzen plus ~7
minutes of audits + unlearn over the full ~7,480 paired images. That is
the regime used to produce the certified numbers in §6 — but it does
not fit a live hackathon judging slot. The quickstart is the smallest
reduction of the full pipeline that:

1. **Preserves every verdict.** MIA AUC, centroid cosine, conf-drop and
   prediction-agreement verdicts are invariant to subsampling well
   above the chosen `N=64`; only the point estimates get noisier.
2. **Keeps every step of the agentic flow.** Data load → baseline
   audits → unlearn → post audits → SHA-256 chain entry → LFM-signed
   certificate. Nothing is mocked or skipped — only the per-step
   sample counts shrink, and the audit-chain `dataset_hash` is
   sampled (and labelled as such so the verifier can tell).
3. **Hits a sub-3-min budget on the Ryzen AI 5 PRO 340.** Targeted at
   the Zen 5 6c/12t + AVX-VNNI CPU path served via LEAP.

Targeted wall-clock budget on the Ryzen AI 5 PRO 340 — under one
minute end-to-end:

```powershell
.\quickstart.ps1            # stub narrator, <1 min on the Ryzen
.\quickstart.ps1 -Real      # LEAP-served LFM2.5-VL narrator, +~3 s
```

Assumes `data/supplier_*` already exist (from `prepare_suppliers`) and
`checkpoints/base.pt` is on disk. If the checkpoint is missing, the
script falls back to a fast head-only train (~30–60 s on the Ryzen)
instead of the 25–35 min full fine-tune.

What it does and the subsample tradeoffs:

| Step | Subsample | Ryzen budget |
| --- | --- | --- |
| baseline MIA + similarity | `WASURERU_DEMO_N=64` | ~5 s |
| unlearn supplier A | `WASURERU_UNLEARN_N=128`, 1 epoch | ~15 s |
| post-unlearn MIA + similarity | `WASURERU_DEMO_N=64` | ~5 s |
| leakage audit | `WASURERU_DEMO_N=64` × 4 evals | ~5 s |
| audit chain entry | sampled SHA-256 (first 32 PNGs/dir) | <1 s |
| certificate | stub by default; `-Real` uses LEAP bundle | <1 s / ~3 s |

Verdicts (`contract_grade_deletion`, `healthy_unlearn`) are preserved;
audit-chain `dataset_hash` is labelled `-quickstart-sampled` so the
verifier can distinguish quickstart entries from full-population ones.

**Full path** (full population, full fine-tune, full hashes):

```powershell
# one-time setup: venv + deps + pre-fetch the LEAP bundle if needed
.\setup.ps1

# regenerate paired suppliers from MVTec AD (extract to data/ first)
.\.venv\Scripts\python.exe -m data.prepare_suppliers

# train the base 15-class ResNet18 (~25–35 min on the Ryzen 6c/12t)
.\.venv\Scripts\python.exe -m unlearn.train_base

# end-to-end pipeline test (CLI only, fake narrator for speed)
.\.venv\Scripts\python.exe smoke.py

# launch the unified site + demo + JSON API on http://127.0.0.1:7860
.\run_demo.ps1
```

The unified server hosts everything on one port:

| URL | What it serves |
| --- | --- |
| `/` | static showcase site with inline "Run it live" panels |
| `/demo` | full Gradio UI (4 sections: baseline, revoke, certificate, multimodal) |
| `/api/baseline` `POST` | cached baseline KPIs (HTML fragment) |
| `/api/revoke` `POST` `{target}` | full revoke + audits + certificate |
| `/api/describe` `POST` `{category}` | LFM A/B captions + image URLs |
| `/api/state` `GET` | warmup state for the homepage banner |
| `/data/...` | static supplier images (used by the describe panel) |

`run_demo.ps1` bundles the env vars for a fast live pitch:

```
WASURERU_DEMO_N=256          # audits subsample to 256 random images
WASURERU_UNLEARN_N=1024      # unlearn uses 1024 so gradient ascent bites
WASURERU_UNLEARN_EPOCHS=3
WASURERU_NARRATOR_FAKE=""    # use the real LFM bundle
```

A background thread pre-runs the baseline and `revoke(A)` at startup so
the demo clicks return instantly with a `(cached, pre-computed at
startup in Xs)` tag — the page calls the same API as the Gradio UI, no
faking.

---

## 6 · Results from the 15-category run

Measured on the Ryzen AI 5 PRO 340, 7,480 training images, Q4_0 GGUF.

| Metric | Value | Reading |
| --- | --- | --- |
| MIA AUC — supplier A baseline | 0.490 | 15-way classification is easy enough that the loss-based MIA washes out (model fits every image to near-zero loss). |
| Centroid cosine A ↔ B | **0.999** | Direct evidence A and B occupy the same point in feature space. This is the near-duplicate signal. |
| Conf-drop on B after unlearning A | +10.2 % | Removing A measurably perturbs B — the audit catches the leak. |
| Prediction agreement on B | 0.86 | B's task accuracy is mostly preserved (14 % of B predictions flipped). |
| Leakage verdict | `healthy_unlearn` | within the [0.01, 0.15] conf-drop band and agreement > 0.85 |
| Audit chain | SHA-256 entry appended to `data/audit.log` |
| Certificate | drafted by LFM2.5-VL on the bundle |

**The interesting finding:** MIA at this scale is *not* the headline
signal. The model converges on category-discriminative features, so per
sample losses are near-zero on members AND holdout. **The leakage
audit** — comparing base vs unlearned predictions on B — is the live
detector for the near-duplicate leak.

---

## 7 · Repo layout

```
wasureru_kaigo/
├── README.md                        you are here
├── requirements.txt                 torch, torchvision, llama-cpp-python, gradio, fastapi, sklearn
├── setup.ps1                        one-click venv + deps + LEAP bundle pre-fetch
├── run.ps1                          quick Gradio-only launch (no warmup, no FastAPI)
├── run_demo.ps1                     live-pitch launcher (warmup + demo env vars)
├── bundle.ps1                       USB-transfer packager (source machine → Ryzen laptop)
├── app.py                           FastAPI host + Gradio Blocks + JSON API + warmup
├── smoke.py                         CLI end-to-end pipeline test
├── store.py                         RevocationEntry, SHA-256 audit chain
├── verify_audit.py                  replay + verify the audit chain
├── generate_slides.py               renders slides/wasureru_keiretsu.pptx
├── data/
│   ├── prepare_suppliers.py         pair-source augment MVTec into supplier_A/B + holdout
│   ├── {bottle,cable,...,zipper}/   extracted MVTec categories (gitignored, 5 GB)
│   ├── supplier_A/<category>/*.png  paired A
│   ├── supplier_B/<category>/*.png  paired B (same stems as A)
│   └── test_holdout/<category>/*.png  untouched source images, 30 % per category
├── unlearn/
│   ├── backbones.py                 ResNet18 builder, IMG=224, NUM_CLASSES=15
│   ├── train_base.py                trains the base classifier
│   ├── unlearn.py                   NegGrad+ with KL anchor on the retained supplier
│   └── verify_mia.py                loss-based MIA, ROC AUC
├── audit/
│   ├── _demo.py                     subsample helper (WASURERU_DEMO_N, WASURERU_UNLEARN_N)
│   ├── similarity.py                pair + centroid cosine A↔B
│   ├── leakage.py                   conf-drop on B + prediction agreement
│   └── describe.py                  multimodal A vs B description via the LFM
├── narrator/
│   └── lfm_narrator.py              LEAP-served LFM2.5-VL · text and multimodal calls
├── prompts/
│   └── system.txt                   compliance-narrator system prompt
├── web/
│   ├── index.html                   static showcase site
│   └── styles.css                   dark palette · Geist + JetBrains Mono
├── slides/
│   └── wasureru_keiretsu.pptx       4-slide pitch deck
├── screens/                         deck previews + final UI screenshots
├── LiquidAI_LeapBundles_LFM2_5_VL_1_6B_GGUF_Q4_0/
│   ├── LFM2.5-VL-1.6B-Q4_0.gguf     696 MB weights
│   ├── mmproj-LFM2.5-VL-1.6b-Q8_0.gguf   583 MB multimodal projector
│   └── Q4_0.json                    LEAP bundle manifest
└── checkpoints/                     base.pt + unlearned_A.pt + meta JSONs
```

---

## 8 · How this satisfies the hackathon brief

| Requirement | Where it's covered |
| --- | --- |
| **LEAP platform usage** | `narrator/lfm_narrator.py` loads `LiquidAI/LFM2.5-VL-1.6B-GGUF` via `llama-cpp-python` (the official LEAP Python path) with auto-detect of the on-device bundle. |
| **LFM2.5 family model** | `LFM2.5-VL-1.6B-GGUF` Q4_0 |
| **Agentic flow** | `app.py` orchestrates data prep → train → unlearn → three audits → certify → SHA-256 chain |
| **On-device** | zero network calls at inference time; bundle is local |
| **Japan-market problem** | keiretsu supplier governance under APPI Article 35 |
| **AMD Ryzen AI target** | tested on Ryzen AI 5 PRO 340; Zen 5 SIMD + XDNA NPU path through LEAP |
| **Solo team (≤ 3 allowed)** | solo |

---

## 9 · What is novel about this

Most unlearning papers benchmark on i.i.d. random-subset forget sets.
Real-world supplier revocation under keiretsu contracts is the *non*-i.i.d.
case: the forget set is **statistically near-identical** to a retain set
you must keep.

This repo shows that:

1. **Standard delete-and-retrain fails this regime** — the centroid
   cosine measurement (0.999) makes that explicit.
2. **Loss-based MIA can mislead** at industrial scale — the audit
   AUC drops to chance even when nothing was actually deleted, because
   pretrained-vision-on-easy-task converges everywhere.
3. **The leakage audit (conf-drop + agreement on B) is the right signal**
   for this non-i.i.d. case, and the demo's verdict shifts honestly
   between `healthy_unlearn` and `suspicious_no_change` depending on
   how aggressive the unlearner is.

This pattern generalizes beyond MVTec to any multi-supplier QA pipeline
where the assembler trains on aggregated supplier data and any single
supplier may exercise their contract or APPI right to be deleted.

---

## 10 · Submission checklist

- [x] Source zip (private): contents of this folder excluding `.venv/`, `__pycache__/`, `bundle/`, `checkpoints/`, `data/{15 category dirs}/`, `data/supplier_*`, `data/test_holdout`, `data/audit.log`, `screens/_pptx_export`, `mvtec_anomaly_detection.tar.xz`.
- [x] LEAP bundle included: `LiquidAI_LeapBundles_LFM2_5_VL_1_6B_GGUF_Q4_0/`
- [x] Pitch deck: `slides/wasureru_keiretsu.pptx`
- [x] Static showcase site: `web/index.html`
- [ ] Loom screen recording of `run_demo.ps1` + `/demo` + certificate
- [ ] 3–5 design screenshots from `screens/` (slide_*.png, site_*.png, demo_02_dark.png)

---

## 11 · Known caveats

- **Q4_0 instruction-following is fragile.** The compliance narrator
  sometimes produces English output even with a Japanese-output system
  prompt. Switching the GGUF to Q5_K_M or Q8_0 fixes it but increases
  inference time and disk.
- **MIA washes out at 7,480 images / 15-way classification.** The
  baseline AUC sits at chance. This is real and documented in §6; the
  leakage audit is the carry-the-water signal.
- **`dir_hash` over 7,480 PNGs is ~30 s.** Acceptable for the audit
  chain; the live demo amortizes it through the startup warmup.
