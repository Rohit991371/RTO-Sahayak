"""Embeddings from sarvam-1, with a deterministic offline fallback.

WHY THIS IS LOCAL AND NOT AN API CALL
-------------------------------------
Sarvam publishes no embeddings endpoint. Its documented API surface is chat,
STT, TTS, translation and vision — there is nothing to POST to. And
`sarvamai/sarvam-1` is a 2B-parameter *base text-generation* model (llama
architecture, hidden_size 2048, 28 layers) that its own model card says
"cannot be used directly as a chat or an instruction-following model". It is
not an embedding model either.

So we use it as an encoder: run the transformer, take `last_hidden_state`, and
masked-mean-pool over real tokens. This is the standard way to get sentence
vectors out of a decoder-only LM without fine-tuning. It is honest about what
it is — not a purpose-trained embedding model, but genuinely multilingual over
the 10 Indic languages sarvam-1 was trained on, which is exactly what the
offline lexical embedder could not do (0% dense hit@1 for Hindi and Odia).

Two implementations behind one interface:

  Sarvam1Embedder  — real model, 2048-dim, semantic + multilingual
  HashEmbedder     — deterministic lexical fallback, also 2048-dim

HashEmbedder is not a stub returning zeros. It is a hashed bag-of-n-grams
model with sublinear term weighting and L2 normalisation, so cosine similarity
over it genuinely works — it just degrades in the expected way (strong on
exact wording, weak on cross-script paraphrase), which the sparse+RRF design
already compensates for.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from abc import ABC, abstractmethod

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9ऀ-ॿ଀-୿]+", re.UNICODE)


class Embedder(ABC):
    """Common interface. `name` is persisted on chunks.embedding_model so a
    corpus embedded by one provider is never silently mixed with another."""

    name: str = "abstract"
    dim: int

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...

    def embed_one(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]


# ---------------------------------------------------------------------------
# Offline deterministic embedder
# ---------------------------------------------------------------------------
class HashEmbedder(Embedder):
    name = "hash-ngram-v1"

    def __init__(self, dim: int) -> None:
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        low = text.lower()
        words = _WORD_RE.findall(low)
        toks: list[str] = list(words)
        # Word bigrams: lets "transfer ownership" score above the two words
        # appearing independently in unrelated chunks.
        toks += [f"{a}_{b}" for a, b in zip(words, words[1:])]
        # Character 4-grams: partial credit for Devanagari/Odia morphology and
        # transliteration variants ("gaadi"/"gadi"), where whole-word matching
        # returns nothing.
        collapsed = " ".join(words)
        toks += [collapsed[i : i + 4] for i in range(0, max(len(collapsed) - 3, 0))]
        return toks

    def _bucket(self, token: str) -> tuple[int, float]:
        h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "big") % self.dim
        # Signed hashing cancels collisions in expectation rather than letting
        # them accumulate as spurious similarity.
        sign = 1.0 if h[4] & 1 else -1.0
        return idx, sign

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            counts: dict[str, int] = {}
            for tok in self._tokens(text):
                counts[tok] = counts.get(tok, 0) + 1
            for tok, count in counts.items():
                idx, sign = self._bucket(tok)
                # Sublinear tf: one repeated word must not dominate the vector.
                vec[idx] += sign * (1.0 + math.log(count))
            norm = math.sqrt(sum(v * v for v in vec))
            out.append([v / norm for v in vec] if norm > 0 else vec)
        return out


# ---------------------------------------------------------------------------
# sarvam-1 as an encoder
# ---------------------------------------------------------------------------
class Sarvam1Embedder(Embedder):
    """Mean-pooled hidden states from sarvamai/sarvam-1.

    The model is loaded lazily and once per process: it is ~5 GB and loading
    it at import time would make every CLI invocation, including `--help`,
    pay for it.
    """

    _lock = threading.Lock()

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dim = settings.embedding_dim
        self.name = f"sarvam-1:{settings.embedding_pooling}-pool"
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._device = "cpu"
        self._fallback = HashEmbedder(settings.embedding_dim)
        self._degraded = False

    # -------------------------------------------------- loading
    def _ensure_loaded(self) -> bool:
        """Load model+tokenizer on first use. Returns False if unavailable."""
        if self._model is not None:
            return True
        if self._degraded:
            return False

        with self._lock:
            if self._model is not None:
                return True
            if self._degraded:
                return False
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                self._torch = torch

                if self.settings.embedding_device == "auto":
                    self._device = "cuda" if torch.cuda.is_available() else "cpu"
                else:
                    self._device = self.settings.embedding_device

                logger.info(
                    "Loading %s on %s (first run downloads ~5GB from Hugging Face)...",
                    self.settings.embedding_model, self._device,
                )

                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.settings.embedding_model
                )
                # AutoModel, not AutoModelForCausalLM: we want the trunk's
                # hidden states, not the LM head's logits over the vocabulary.
                self._model = AutoModel.from_pretrained(
                    self.settings.embedding_model,
                    torch_dtype=torch.float32 if self._device == "cpu" else torch.bfloat16,
                )
                self._model.eval()
                self._model.to(self._device)

                # sarvam-1 has no pad token (it is a base LM); reuse EOS so
                # batched tokenisation can pad.
                if self._tokenizer.pad_token is None:
                    self._tokenizer.pad_token = self._tokenizer.eos_token

                actual = int(self._model.config.hidden_size)
                if actual != self.dim:
                    # Hard failure, not a silent resize: a dimension mismatch
                    # means the vector column is wrong and every future search
                    # returns garbage.
                    raise ValueError(
                        f"sarvam-1 hidden_size is {actual} but EMBEDDING_DIM is "
                        f"{self.dim}. Set EMBEDDING_DIM={actual} in app/config.py "
                        f"AND vector({actual}) in db/migrations/001_init.sql, then "
                        f"re-ingest with --reembed."
                    )

                logger.info("sarvam-1 loaded: hidden_size=%d device=%s", actual, self._device)
                return True

            except ImportError as exc:
                msg = (
                    f"sarvam-1 embeddings need torch + transformers ({exc}). "
                    f"Install with: pip install torch transformers"
                )
                if not self.settings.embedding_allow_fallback:
                    raise RuntimeError(msg) from exc
                logger.warning("%s — falling back to %s.", msg, self._fallback.name)
                self._degraded = True
                self.name = self._fallback.name
                return False
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001
                msg = f"could not load {self.settings.embedding_model}: {exc}"
                if not self.settings.embedding_allow_fallback:
                    raise RuntimeError(msg) from exc
                logger.warning("%s — falling back to %s.", msg, self._fallback.name)
                self._degraded = True
                self.name = self._fallback.name
                return False

    # -------------------------------------------------- encoding
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not self._ensure_loaded():
            return self._fallback.embed_batch(texts)

        torch = self._torch
        out: list[list[float]] = []
        bs = max(1, self.settings.embedding_batch_size)

        try:
            for start in range(0, len(texts), bs):
                batch = [t if t.strip() else " " for t in texts[start : start + bs]]
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.settings.embedding_max_length,
                    return_tensors="pt",
                ).to(self._device)

                with torch.no_grad():
                    hidden = self._model(**enc).last_hidden_state  # (B, T, 2048)

                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)

                if self.settings.embedding_pooling == "last":
                    # Final non-pad position. For a causal LM that token has
                    # attended to the whole sequence, but it is also the most
                    # position-sensitive choice — hence mean is the default.
                    lengths = enc["attention_mask"].sum(dim=1) - 1
                    pooled = hidden[torch.arange(hidden.size(0)), lengths]
                else:
                    # Masked mean: padding must not drag vectors toward zero.
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

                # L2 normalise so cosine distance in pgvector is a pure angle
                # comparison and HNSW's vector_cosine_ops behaves as intended.
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
                out.extend(pooled.cpu().tolist())

            return out

        except Exception as exc:  # noqa: BLE001
            logger.error(
                "sarvam-1 encoding failed mid-batch (%s); falling back to %s for "
                "this call. Retrieval quality will be lexical-only.",
                type(exc).__name__, self._fallback.name,
            )
            return self._fallback.embed_batch(texts)


def get_embedder(settings: Settings | None = None) -> Embedder:
    settings = settings or get_settings()
    if settings.embedding_provider == "sarvam1":
        return Sarvam1Embedder(settings)
    logger.info(
        "EMBEDDING_PROVIDER=hash — using %s offline embedder (%d dims).",
        HashEmbedder.name, settings.embedding_dim,
    )
    return HashEmbedder(settings.embedding_dim)


def cosine(a: list[float], b: list[float]) -> float:
    """Used by the semantic chunker's breakpoint detection."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
