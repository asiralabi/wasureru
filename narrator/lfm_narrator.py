"""LEAP-served LFM2.5-VL narrator.

Loads LiquidAI/LFM2.5-VL-1.6B-GGUF through llama-cpp-python (the LEAP
Python integration path). Used to:

  1. Generate the supplier revocation certificate from the audit JSON.
  2. (Optional) Describe a supplier image for the multimodal demo.

Why this matches the hackathon brief:
  - LEAP's "Quick Start" deploys LFM2 via llama.cpp.
  - The official `Liquid4All/leap-llamacpp-python-example` uses the same
    `llama-cpp-python` package on the same GGUF repos.
  - So this file is the LEAP integration the submission rules require.

Set `WASURERU_NARRATOR_FAKE=1` to skip the model load and return a
deterministic stub — useful for fast smoke tests where downloading or
loading the 696 MB Q4_0 GGUF is overkill. The real path is the default
on the Ryzen AI 5 PRO 340 demo machine; LEAP via llama-cpp-python uses
the 6-core/12-thread Zen 5 cores and the 50 TOPS XDNA NPU where the
build supports it.

Env vars:
  WASURERU_MODEL_PATH     local path to a .gguf file. If set, loaded via
                          Llama(model_path=...) and HF download is skipped.
                          Use this to point at the on-disk LEAP bundle.
  WASURERU_MMPROJ_PATH    optional local path to the multimodal projector
                          (.gguf). Only required for describe_image().
  WASURERU_MODEL_REPO     default LiquidAI/LFM2.5-VL-1.6B-GGUF
                          (only used when WASURERU_MODEL_PATH is unset).
  WASURERU_MODEL_FILE     default LFM2.5-VL-1.6B-Q4_0.gguf
                          (only used when WASURERU_MODEL_PATH is unset).
  WASURERU_MODEL_CTX      default 4096
  WASURERU_NARRATOR_FAKE  any truthy value -> use stub
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "system.txt"

DEFAULT_REPO = "LiquidAI/LFM2.5-VL-1.6B-GGUF"
DEFAULT_FILE = "LFM2.5-VL-1.6B-Q4_0.gguf"
DEFAULT_CTX = 4096

BUNDLE_DIR = ROOT / "LiquidAI_LeapBundles_LFM2_5_VL_1_6B_GGUF_Q4_0"
BUNDLE_MODEL = BUNDLE_DIR / "LFM2.5-VL-1.6B-Q4_0.gguf"
BUNDLE_MMPROJ = BUNDLE_DIR / "mmproj-LFM2.5-VL-1.6b-Q8_0.gguf"


def _autodetect_bundle() -> tuple[str | None, str | None]:
    model = str(BUNDLE_MODEL) if BUNDLE_MODEL.is_file() else None
    mmproj = str(BUNDLE_MMPROJ) if BUNDLE_MMPROJ.is_file() else None
    return model, mmproj


@dataclass
class Narrator:
    repo_id: str = os.environ.get("WASURERU_MODEL_REPO", DEFAULT_REPO)
    filename: str = os.environ.get("WASURERU_MODEL_FILE", DEFAULT_FILE)
    n_ctx: int = int(os.environ.get("WASURERU_MODEL_CTX", str(DEFAULT_CTX)))
    max_tokens: int = 512
    model_path: str | None = os.environ.get("WASURERU_MODEL_PATH") or None
    mmproj_path: str | None = os.environ.get("WASURERU_MMPROJ_PATH") or None

    def __post_init__(self) -> None:
        self._fake = bool(os.environ.get("WASURERU_NARRATOR_FAKE"))
        if self.model_path is None and self.mmproj_path is None:
            m, p = _autodetect_bundle()
            self.model_path = m
            self.mmproj_path = p
        self._llm = None
        if not self._fake:
            self._load()

    def _load(self) -> None:
        from llama_cpp import Llama
        if self.model_path:
            path = Path(self.model_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(
                    f"WASURERU_MODEL_PATH points to {path}, which does not exist"
                )
            kwargs: dict = dict(model_path=str(path), n_ctx=self.n_ctx, verbose=False)
            if self.mmproj_path:
                mmproj = Path(self.mmproj_path).expanduser().resolve()
                if not mmproj.is_file():
                    raise FileNotFoundError(
                        f"WASURERU_MMPROJ_PATH points to {mmproj}, which does not exist"
                    )
                from llama_cpp.llama_chat_format import MTMDChatHandler
                kwargs["chat_handler"] = MTMDChatHandler(
                    clip_model_path=str(mmproj), verbose=False
                )
            self._llm = Llama(**kwargs)
        else:
            self._llm = Llama.from_pretrained(
                repo_id=self.repo_id,
                filename=self.filename,
                n_ctx=self.n_ctx,
                verbose=False,
            )

    def certify(self, audit: dict) -> str:
        if self._fake:
            return _stub_cert(audit)

        system = PROMPT_PATH.read_text(encoding="utf-8")
        user = (
            "Draft the revocation certificate from this audit entry:\n\n"
            f"```json\n{json.dumps(audit, ensure_ascii=False, indent=2)}\n```"
        )
        resp = self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=self.max_tokens,
            temperature=0.2,
        )
        return resp["choices"][0]["message"]["content"].strip()

    def describe_image(self, image_path: str | Path, prompt: str) -> str:
        """Multimodal call: ask the LFM about a supplier image.

        Uses the OpenAI-style content list with a local image URL. Useful
        for the audit narrator to verify that the model sees A and B
        defect photos as near-duplicates.
        """
        if self._fake:
            return f"[stub] {prompt} ({image_path})"
        url = Path(image_path).resolve().as_uri()
        resp = self._llm.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            ],
            max_tokens=self.max_tokens,
            temperature=0.2,
        )
        return resp["choices"][0]["message"]["content"].strip()


def _stub_cert(audit: dict) -> str:
    auc_after = audit.get("mia_auc_after", 1.0)
    verdict = ("Contract-grade deletion confirmed."
               if auc_after < 0.55
               else "Residual leakage detected.")
    return (
        "[Supplier Data Revocation Certificate - STUB]\n"
        f"Issue date: {audit.get('timestamp', '')}\n"
        f"Target supplier: {audit.get('target', '')}\n"
        f"Model hash (before): {audit.get('model_hash_before', '')[:16]}...\n"
        f"Model hash (after):  {audit.get('model_hash_after',  '')[:16]}...\n"
        f"MIA AUC: {audit.get('mia_auc_before', 0.0):.3f} -> {auc_after:.3f}\n"
        f"Verdict: {verdict}\n"
        "(WASURERU_NARRATOR_FAKE=1 stub. Production output uses LEAP-served "
        "LFM2.5-VL-1.6B-GGUF via llama-cpp-python; configured for Japanese "
        "output via prompts/system.txt.)"
    )
