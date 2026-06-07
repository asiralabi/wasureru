# PITCH PLAYBOOK — Wasureru Keiretsu

**Total time: 5 minutes.** Speech is short on purpose — easy to remember, easy to hit the timer.

---

## Before you walk on stage (do this ~7 min before your slot)

1. Open a terminal on the Ryzen ThinkPad in the project folder.
2. Run: `.\run_demo.ps1`
3. Open two browser tabs:
   - Tab 1: `http://127.0.0.1:7860/` (the showcase site)
   - Tab 2: `http://127.0.0.1:7860/demo` (the full Gradio UI, for backup)
4. Wait until the green banner on the homepage says **"Warmed up · baseline cached … revoke(A) cached … clicks return instantly"**. That's your green light.
5. Open `slides/wasureru_keiretsu.pptx` in presenter mode on the second screen.

---

## The 5-minute talk track

### Slide 1 — Title (0:00 → 0:30)

> "Hi, I'm Asir. My project is called **Wasureru Keiretsu** — Japanese for *forget the supplier network*."
>
> "The central claim is one line: **removing data does not mean removing knowledge** — not when two suppliers ship near-duplicate data."
>
> "I'll show you the problem, the system, and a 90-second live demo on this Ryzen ThinkPad."

[advance to slide 2]

### Slide 2 — The keiretsu problem (0:30 → 1:20)

> "In a Japanese keiretsu, multiple tier-2 suppliers ship the **same part** to the **same spec**. So Supplier A and Supplier B are photos of the same metal nut taken with different cameras."
>
> "When a contract says 'delete Supplier A', the standard answer is 'delete A and retrain'."
>
> "That **doesn't work**. Because A and B are visually near-identical, anything the model learned from A is still encoded in B. The knowledge survives — it just moves."

[point to the big "≠" callout, advance to slide 3]

### Slide 3 — The system (1:20 → 2:10)

> "So I built a two-layer system. A small ResNet18 is the **trainable** part — that's what gets unlearned. And LFM2.5-VL on LEAP is the **agent** that signs the compliance certificate on this Ryzen NPU."
>
> "The pipeline is five steps: prepare paired suppliers, train, unlearn with NegGrad+ and a KL anchor, run three audits, certify."
>
> "The three audits are the heart of it. **MIA** asks 'can we still tell A was in training'. **Similarity** asks 'how close were A and B to begin with'. **Leakage** asks 'did removing A actually move B's predictions'. Each one catches a different failure mode."

[switch to browser tab 1 — the homepage]

### Live demo on the homepage (2:10 → 4:00)

> "Let me show you this running live on the Ryzen ThinkPad. Everything you're about to see is computed on this laptop — no cloud."

**Click 1 — "Run baseline"** *(KPI cards appear instantly)*

> "Here's the baseline audit. Look at the third number — **centroid cosine 0.999**. That means at the feature level, Supplier A and Supplier B are sitting on top of each other. They are mathematically the same supplier to the model."

**Click 2 — "Execute revocation"** *(unlearn + 4 KPIs + certificate appear)*

> "Now I revoke Supplier A. Look at the **leakage verdict** — it says **`suspicious_no_change`**. The unlearner ran, but the conf-drop on Supplier B is basically zero. Agreement on B is 99 percent. Almost nothing moved."
>
> "That's the audit doing its job. It is **refusing to certify** a deletion that didn't really happen. This is exactly the near-duplicate leak — A was 'deleted' but its knowledge is still encoded in B, and the system is telling us so."
>
> "And here — drafted by **LFM2.5-VL on this Ryzen NPU via LEAP** — is the compliance certificate. Real model hashes, real audit numbers, signed on-device."

**Click 3 — "Describe A vs B"** *(LFM multimodal, ~5 sec, then two images + descriptions)*

> "Last thing. I asked LFM2.5-VL to describe one image from each supplier. Same nut, same defect. The descriptions are **interchangeable**. The model is confirming with words what the audit confirmed with numbers."

[switch back to slide 4]

### Slide 4 — Results and close (4:00 → 4:50)

> "So what you saw: centroid cosine **0.999** — A and B are mathematically the same supplier. Verdict **`suspicious_no_change`** — the audit refused to certify a deletion that didn't really happen. Audit chain signed with SHA-256."
>
> "Two takeaways. First — at industrial scale, **standard MIA washes out**. The leakage audit is what catches the near-duplicate leak. Second — every step ran **on-device** on the AMD Ryzen NPU via LEAP. Zero network calls."
>
> "This generalizes to any multi-supplier QA pipeline. Thank you."

[4:50 → 5:00 buffer for breath / advance to Q&A slide]

---

## Click cheat-sheet

| When | Where | What | Visible result |
| --- | --- | --- | --- |
| 2:15 | Homepage `#live` panel | **Run baseline** | 4 KPI cards in green (MIA-A, MIA-B, pair-cosine, centroid 0.999) |
| 2:45 | Same panel | **Execute revocation** | 4 post-revoke KPI cards + the LFM certificate text |
| 3:30 | Same panel | **Describe A vs B** (category = metal_nut) | Two supplier images + two LFM descriptions + the "interchangeable" line |

All three buttons return in under 200 ms (cached) except **Describe** which calls the real LFM live (~5 s). Talk through "asking the LFM to look at both photos…" while it streams.

---

## If something breaks

| Failure | Fallback |
| --- | --- |
| Banner still says "warmup in progress" when you start | Keep talking through slide 3 — warmup finishes in another minute, the click will work. |
| Real LFM describe call hangs | Go straight to **Tab 2** (`/demo`) — same panel, same data, but launched with `WASURERU_NARRATOR_FAKE=1` would return the stub instantly. (Don't pre-set this — only if needed.) |
| Browser tab dies | Slide 4 already shows the same numbers — pivot to "this is what you would have seen." |
| Out of time | Skip slide 3 detail; jump straight to demo after slide 2. Slide 3 is the easiest to compress. |

---

## Numbers you must remember

- **0.999** — centroid cosine A↔B (the killer number — A and B are the same supplier in feature space)
- **`suspicious_no_change`** — the leakage verdict — say it slowly, it's the demo's punchline
- **~0** conf-drop, **0.99** agreement on B — proof the unlearn moved nothing
- **15 categories, 7,480 training images, Ryzen AI 5 PRO 340**
- **50 TOPS** — Ryzen NPU rating
- **1.6 B parameters** — LFM2.5-VL size
- **on-device, zero network calls**

Everything else, you can read off the screen.
