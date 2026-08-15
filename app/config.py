"""Central configuration — Sarvam-only stack.

Every tunable and every secret is read here, once, from the environment. No
other module calls os.getenv for a secret, which is what makes the
mock-vs-live decision auditable in one place.

MODEL STACK (all Sarvam, no other vendor):

  chat        Sarvam-105B          POST /v2/chat/completions  (OpenAI-compatible)
  STT         Saaras v3            POST /speech-to-text-translate
  TTS         Bulbul v3            POST /text-to-speech
  vision      Sarvam Vision 1.5    POST /parse/parsepdf  (Document AI)
  embeddings  sarvam-1, local      mean-pooled hidden states, 2048-dim

Two facts drove the embedding decision and are worth stating because they are
counter-intuitive:

  1. Sarvam publishes NO embeddings endpoint. Its documented API surface is
     chat, STT, TTS, translation and vision. There is nothing to call.
  2. `sarvamai/sarvam-1` is a 2B-parameter BASE text-generation model
     (llama architecture, hidden_size 2048, 28 layers), explicitly "meant to
     be finetuned... cannot be used directly as a chat or instruction-following
     model". It is not an embedding model either.

So embeddings are produced by loading sarvam-1 locally and mean-pooling its
last hidden states. That yields real multilingual 2048-dim vectors — which is
what fixes the Hindi/Odia retrieval failure the offline lexical embedder had.
EMBEDDING_DIM is therefore 2048 and must match vector(2048) in the migration.
"""

from __future__ import annotations

import functools
import pathlib
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# sarvam-1 hidden_size. MUST match vector(N) in db/migrations/001_init.sql.
# Changing one without the other produces a runtime insert error.
EMBEDDING_DIM = 2048

# app/config.py -> parent -> project root (…/hackathon)
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _autodetect_vision_source_dir() -> str:
    """Best-effort default for where the scraped source PDFs live.

    An explicit VISION_SOURCE_DIR in .env / the environment always wins —
    pydantic-settings applies that before this default_factory ever runs.
    Absent that, this picks the first candidate that actually exists on
    disk, so the hardcoded Windows path from earlier builds never leaks in
    as a silent no-op on someone else's machine:

      1. <project_root>/../data   — the common layout: project folder and a
         sibling "data" folder scraped separately (e.g. …/hackathon and
         …/data next to it).
      2. <project_root>/data/raw/pdfs  — a source-PDF folder kept inside the
         project itself.
      3. <project_root>/data/raw       — fallback: wherever the prepared
         dataset already lives, so vision ingest still has *something* to
         scan rather than pointing at a folder that can never exist.
    """
    candidates = [
        _PROJECT_ROOT.parent / "data",
        _PROJECT_ROOT / "data" / "raw" / "pdfs",
        _PROJECT_ROOT / "data" / "raw",
    ]
    for c in candidates:
        if c.is_dir():
            return str(c)
    return str(candidates[0])

# Sarvam Document AI hard limits, confirmed from the API docs. The 10-page cap
# is per-request and is NOT raised by upgrading plan tier, so PDFs must be
# split client-side.
VISION_MAX_PAGES = 10
VISION_MAX_FILE_BYTES = 50 * 1024 * 1024


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ---------------- database ----------------
    database_url: str = Field(
        default="", description="postgresql+psycopg2://user:pass@host:5432/db"
    )
    db_pool_size: int = 5
    db_max_overflow: int = 10

    # ---------------- Sarvam: the single API key for everything ----------------
    # One key unlocks chat, STT, TTS and vision. Absent -> every capability
    # runs in a realistic mock mode and the app still works end to end.
    sarvam_api_key: str | None = None
    sarvam_base_url: str = "https://api.sarvam.ai"

    # ---------------- chat (Sarvam-105B) ----------------
    # 105B on the OpenAI-compatible /v2 endpoint, 128K context. Chosen over
    # the deprecated sarvam-m (removed from the API) and over sarvam-30b
    # (deprecated, migrate-to-105b per Sarvam's own docs).
    chat_model: str = "sarvam-105b"
    # Conversational sibling, used for the voice path where replies should be
    # shorter and more spoken-register.
    chat_model_conversational: str = "sarvam-105b-conversations"
    chat_completions_path: str = "/v2/chat/completions"
    max_output_tokens: int = 1400
    # Sarvam's documented default is 0.2 and the range is 0-2. Low but non-zero:
    # zero makes refusals read as identical robotic boilerplate, and the
    # grounded facts are protected by post-hoc validation, not by determinism.
    temperature: float = 0.2
    # low | medium | high, or None to leave thinking mode off. Off by default:
    # this generation task is constrained rewriting of retrieved text into a
    # fixed JSON shape, not a reasoning problem, and thinking tokens cost
    # latency a citizen-facing tool is judged on.
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    # Sarvam-105B supports response_format json_schema for guaranteed
    # schema-matching output. Enabled: it removes a whole class of parse errors.
    use_structured_outputs: bool = True

    # ---------------- embeddings (sarvam-1, local) ----------------
    # sarvam1 = load the real model (needs torch + transformers, ~5GB download)
    # hash    = deterministic offline lexical fallback, same 2048 dims
    embedding_provider: Literal["sarvam1", "hash"] = "sarvam1"
    embedding_model: str = "sarvamai/sarvam-1"
    embedding_dim: int = EMBEDDING_DIM
    # mean = masked mean-pool over last_hidden_state (best general default for
    # a decoder LM used as an encoder); last = final non-pad token only.
    embedding_pooling: Literal["mean", "last"] = "mean"
    embedding_batch_size: int = 8
    embedding_max_length: int = 512
    # cpu | cuda | auto. auto picks cuda when torch reports it available.
    embedding_device: Literal["auto", "cpu", "cuda"] = "auto"
    # Allow silently falling back to the hash embedder if torch/model are
    # missing. Set false to make a missing model a hard startup error.
    embedding_allow_fallback: bool = True

    # ---------------- STT (Saaras v3) ----------------
    saaras_model: str = "saaras:v3"
    stt_path: str = "/speech-to-text-translate"
    # Saaras v3 modes: transcribe, translate, verbatim, translit, codemix.
    # 'translate' is used so an Odia/Hindi recording yields text the
    # English-language corpus can be searched with, while the reported
    # language_code still records what the citizen actually spoke.
    saaras_mode: Literal["transcribe", "translate", "verbatim", "translit", "codemix"] = "translate"
    # Below this, ask the citizen to retype rather than answer a guess. 0.60
    # lets code-mixed Hinglish through while still catching genuine garble.
    stt_confidence_threshold: float = 0.60

    # ---------------- TTS (Bulbul v3) ----------------
    bulbul_model: str = "bulbul:v3"
    tts_path: str = "/text-to-speech"
    bulbul_speaker: str = "anushka"
    # Slightly slower than default: these are procedural instructions
    # containing form numbers, and a citizen may be writing them down.
    bulbul_pace: float = 0.95
    bulbul_sample_rate: int = 16000

    # ---------------- Vision (Sarvam Vision 1.5 / Document AI) ----------------
    vision_model: str = "sarvam-vision"
    vision_digitise_path: str = "/parse/parsepdf"
    vision_max_pages: int = VISION_MAX_PAGES
    vision_max_file_bytes: int = VISION_MAX_FILE_BYTES
    vision_output_format: Literal["md", "html"] = "md"
    vision_language: str = "en-IN"
    # Bulk-ingest source: the Parivahan form PDFs already on disk. Auto-detects
    # a sibling "data" folder next to the project (see
    # _autodetect_vision_source_dir above); set VISION_SOURCE_DIR to override.
    vision_source_dir: str = Field(default_factory=_autodetect_vision_source_dir)
    vision_cache_dir: str = "data/vision_cache"
    # Cap for a demo run so a first ingest does not process ~100 PDFs at
    # Rs 1.5/page. 0 = no limit.
    vision_max_documents: int = 12

    # ---------------- retrieval ----------------
    retrieval_top_k: int = 8
    dense_candidates: int = 30
    sparse_candidates: int = 30
    rrf_k: int = 60
    # Refuse below this fused score. A confidently wrong document checklist
    # costs a citizen a wasted trip to the RTO.
    min_fused_score: float = 0.015
    hnsw_ef_search: int = 64

    # ---------------- chunking ----------------
    max_chunk_tokens: int = 512
    recursive_chunk_overlap: int = 48
    step_window_size: int = 3
    semantic_breakpoint_percentile: float = 0.75

    # ---------------- prompts ----------------
    prompt_version: str = "v2"

    # ---------------- guardrails ----------------
    rate_limit_ask: str = "12/minute"
    rate_limit_audio: str = "6/minute"
    rate_limit_speak: str = "20/minute"
    rate_limit_feedback: str = "30/minute"
    rate_limit_vision: str = "4/minute"
    max_query_chars: int = 800
    max_audio_bytes: int = 8 * 1024 * 1024
    api_key_required: bool = False
    demo_api_key: str | None = None

    # ---------------- app ----------------
    app_env: Literal["local", "docker", "prod"] = "local"
    log_level: str = "INFO"
    api_base_url: str = "http://localhost:8000"
    dataset_version: str = "2.1"
    dataset_path: str = "data/raw/odisha_rto_services_v2.1.json"

    @field_validator("temperature")
    @classmethod
    def _temp_range(cls, v: float) -> float:
        # Sarvam documents 0-2, unlike Anthropic's 0-1.
        if not 0.0 <= v <= 2.0:
            raise ValueError("temperature must be in [0.0, 2.0] for Sarvam models")
        return v

    @field_validator("vision_max_pages")
    @classmethod
    def _page_cap(cls, v: int) -> int:
        if v > VISION_MAX_PAGES:
            raise ValueError(
                f"Sarvam Document AI rejects requests over {VISION_MAX_PAGES} pages "
                f"with 400 invalid_request_error. The cap is not raised by plan "
                f"tier; split documents instead."
            )
        return v

    # ---------------- derived capability flags ----------------
    @property
    def sarvam_live(self) -> bool:
        """One key gates chat, STT, TTS and vision alike."""
        return bool(self.sarvam_api_key)

    @property
    def chat_live(self) -> bool:
        return self.sarvam_live

    @property
    def vision_live(self) -> bool:
        return self.sarvam_live

    @property
    def embeddings_live(self) -> bool:
        """Embeddings are local, so they do NOT depend on the API key —
        only on whether the sarvam-1 weights can be loaded."""
        return self.embedding_provider == "sarvam1"

    def mode_banner(self) -> dict[str, str]:
        """Surfaced in the UI and GET /health so nobody demos a mock
        believing it is live, or vice versa."""
        live, mock = "LIVE", "MOCK"
        return {
            "chat": live if self.chat_live else mock,
            "embeddings": live if self.embeddings_live else mock,
            "stt": live if self.sarvam_live else mock,
            "tts": live if self.sarvam_live else mock,
            "vision": live if self.vision_live else mock,
        }

    def model_banner(self) -> dict[str, str]:
        return {
            "chat": self.chat_model,
            "embeddings": (
                self.embedding_model if self.embeddings_live else "hash-ngram (offline)"
            ),
            "stt": self.saaras_model,
            "tts": self.bulbul_model,
            "vision": self.vision_model,
        }


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
