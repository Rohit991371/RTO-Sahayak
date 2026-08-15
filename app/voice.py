"""Sarvam voice clients: Saaras (STT) and Bulbul (TTS).

Both are thin, swappable adapters. They are wrapped as MCP tools in
mcp_server/tools.py — the orchestrator never imports this module directly, so
replacing Sarvam with another vendor means editing one file and no
orchestration code.

Mock mode is realistic rather than empty:

* STT returns one of a set of recorded-style transcripts in the requested
  language, chosen deterministically from the audio bytes so the same
  recording always yields the same transcript. The Hindi and Odia fixtures are
  real transport queries a citizen would plausibly speak.
* TTS synthesises an actual audible WAV — a short spoken-cadence tone
  envelope, length proportional to the text. It is not speech, and the UI says
  so, but it proves the audio path end-to-end: encode, transport, decode,
  play. A silent or zero-byte stub would hide bugs in exactly that path.

Low STT confidence never produces a guessed answer. It returns
low_confidence=True and the orchestrator asks the citizen to retype or
re-record, per the requirement.
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import math
import struct
import time
import wave

import httpx

from app.config import Settings, get_settings
from app.models import TranscriptionResult

logger = logging.getLogger(__name__)

# Sarvam language codes differ from our internal short codes.
_SARVAM_LANG = {
    "hi": "hi-IN", "or": "od-IN", "en": "en-IN",
    "hinglish": "hi-IN", "unknown": "hi-IN",
}
_FROM_SARVAM = {
    "hi-IN": "hi", "od-IN": "or", "or-IN": "or", "en-IN": "en", "en-US": "en",
}


# ===========================================================================
# Mock fixtures — realistic transport queries, not lorem ipsum
# ===========================================================================
_MOCK_TRANSCRIPTS: dict[str, list[tuple[str, float]]] = {
    "hi": [
        ("मुझे अपनी गाड़ी का ownership transfer करना है, कौन से documents चाहिए?", 0.93),
        ("लर्निंग लाइसेंस के लिए क्या कागजात लगते हैं?", 0.91),
        ("मेरा ड्राइविंग लाइसेंस expire हो गया है, renewal कैसे करूं?", 0.89),
        ("गाड़ी दूसरे राज्य ले जाने के लिए NOC कैसे मिलेगा?", 0.87),
        ("मेरा RC खो गया है, duplicate कैसे बनवाऊं?", 0.90),
    ],
    "or": [
        ("ମୋର ଗାଡ଼ିର ମାଲିକାନା ପରିବର୍ତ୍ତନ ପାଇଁ କଣ ଦଲିଲ ଦରକାର?", 0.88),
        ("ଲର୍ନିଂ ଲାଇସେନ୍ସ ପାଇଁ କେମିତି ଆବେଦନ କରିବି?", 0.86),
        ("ମୋର ଡ୍ରାଇଭିଂ ଲାଇସେନ୍ସ ନବୀକରଣ କରିବାକୁ ଚାହେଁ", 0.85),
    ],
    "en": [
        ("What documents do I need to transfer ownership of my two wheeler?", 0.96),
        ("How do I apply for a learner licence in Odisha?", 0.95),
        ("My RC is lost, how do I get a duplicate?", 0.94),
        ("I am moving to another state, what is the NOC process?", 0.93),
    ],
    # Deliberately low-confidence fixture. Selecting language 'unknown'
    # exercises the retype-or-rerecord path so the fallback is demonstrable
    # rather than merely coded.
    "unknown": [("... transfer ... kaagaz ...", 0.34)],
}


def _pick_mock(audio_bytes: bytes, language: str) -> tuple[str, float]:
    """Deterministic choice keyed on the audio content, so re-submitting the
    same recording is stable across runs (important for eval reproducibility)."""
    pool = _MOCK_TRANSCRIPTS.get(language) or _MOCK_TRANSCRIPTS["en"]
    digest = hashlib.blake2b(audio_bytes or b"empty", digest_size=4).digest()
    idx = int.from_bytes(digest, "big") % len(pool)
    return pool[idx]


def _synth_wav(text: str, *, sample_rate: int = 16000) -> bytes:
    """Generate an audible placeholder waveform.

    Speech-like cadence: one tone burst per word with short gaps, pitch varying
    by word length, amplitude-enveloped to avoid clicks. This is explicitly not
    speech — it is a signal that proves the encode/transport/decode/play chain
    works. The UI labels it as a mock.
    """
    words = text.split() or ["sound"]
    words = words[:60]  # cap length; a 900-word answer needn't be 3 minutes
    frames = bytearray()

    for i, word in enumerate(words):
        # 110-260 Hz: speech fundamental range, so it reads as voice-like.
        freq = 110 + (len(word) * 13 + i * 7) % 150
        dur = min(0.34, 0.07 + len(word) * 0.022)
        n = int(sample_rate * dur)
        for s in range(n):
            t = s / sample_rate
            # Raised-cosine envelope prevents the clicks a bare sine would give.
            env = 0.5 * (1 - math.cos(2 * math.pi * min(s / max(n - 1, 1), 1.0)))
            # A second harmonic makes it sound less like a test tone.
            val = math.sin(2 * math.pi * freq * t) * 0.6 + \
                  math.sin(4 * math.pi * freq * t) * 0.15
            frames += struct.pack("<h", int(val * env * 11000))
        # Inter-word gap.
        frames += b"\x00\x00" * int(sample_rate * 0.05)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


# ===========================================================================
# Saaras STT
# ===========================================================================
class SaarasSTT:
    """Speech-to-text. Uses speech-to-text-translate so a Hindi or Odia
    recording yields text the English-language corpus can be searched with,
    while `language_code` still reports what the citizen actually spoke — that
    distinction is what gets logged for the audit table."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def is_live(self) -> bool:
        return self.settings.sarvam_live

    def transcribe(
        self, audio_bytes: bytes, *, language_hint: str | None = None,
        filename: str = "audio.wav",
    ) -> TranscriptionResult:
        if not audio_bytes:
            return TranscriptionResult(
                transcript="", detected_language="unknown", confidence=0.0,
                is_mock=not self.is_live, low_confidence=True,
                message="No audio received. Please record again or type your question.",
            )

        if len(audio_bytes) > self.settings.max_audio_bytes:
            return TranscriptionResult(
                transcript="", detected_language="unknown", confidence=0.0,
                is_mock=not self.is_live, low_confidence=True,
                message=(
                    f"Recording too large "
                    f"({len(audio_bytes) // 1024} KB, limit "
                    f"{self.settings.max_audio_bytes // 1024} KB). "
                    "Please record a shorter question."
                ),
            )

        if not self.is_live:
            return self._mock(audio_bytes, language_hint)

        try:
            url = (
                f"{self.settings.sarvam_base_url.rstrip('/')}"
                f"{self.settings.stt_path}"
            )
            # Saaras v3 modes: transcribe | translate | verbatim | translit |
            # codemix. Default is 'translate' so an Odia/Hindi recording yields
            # text the English corpus can be searched with, while
            # language_code still reports what the citizen actually spoke.
            data = {
                "model": self.settings.saaras_model,
                "mode": self.settings.saaras_mode,
            }
            if language_hint and language_hint in _SARVAM_LANG:
                data["language_code"] = _SARVAM_LANG[language_hint]

            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    url,
                    headers={"api-subscription-key": self.settings.sarvam_api_key or ""},
                    files={"file": (filename, audio_bytes, "audio/wav")},
                    data=data,
                )
                resp.raise_for_status()
                payload = resp.json()

            transcript = (payload.get("transcript") or "").strip()
            sarvam_lang = payload.get("language_code") or ""
            detected = _FROM_SARVAM.get(sarvam_lang, language_hint or "unknown")

            # Saaras does not always return a confidence score. Absent one,
            # infer from transcript substance rather than assuming success:
            # an empty or 2-character transcript is a failure regardless of
            # what the HTTP status said.
            raw_conf = payload.get("confidence")
            if isinstance(raw_conf, (int, float)):
                confidence = float(raw_conf)
            else:
                confidence = 0.85 if len(transcript) >= 10 else (
                    0.5 if len(transcript) >= 3 else 0.0
                )

            low = confidence < self.settings.stt_confidence_threshold or not transcript
            return TranscriptionResult(
                transcript=transcript, detected_language=detected,
                confidence=round(confidence, 3), is_mock=False, low_confidence=low,
                message=(
                    "I could not understand that clearly. Please type your "
                    "question, or record again in a quieter place."
                ) if low else None,
            )

        except Exception as exc:  # noqa: BLE001
            # Never guess a transcript on failure. Asking the citizen to type
            # is the only safe degradation — a wrong transcript produces a
            # confidently wrong answer to a question nobody asked.
            logger.error("Saaras STT failed: %s", exc)
            return TranscriptionResult(
                transcript="", detected_language="unknown", confidence=0.0,
                is_mock=False, low_confidence=True,
                message=(
                    "Voice input is temporarily unavailable. Please type your "
                    "question instead."
                ),
            )

    def _mock(self, audio_bytes: bytes, language_hint: str | None) -> TranscriptionResult:
        lang = language_hint if language_hint in _MOCK_TRANSCRIPTS else "en"
        transcript, confidence = _pick_mock(audio_bytes, lang)
        low = confidence < self.settings.stt_confidence_threshold
        return TranscriptionResult(
            transcript="" if low else transcript,
            detected_language="unknown" if low else lang,
            confidence=confidence, is_mock=True, low_confidence=low,
            message=(
                "I could not understand that clearly. Please type your question, "
                "or record again."
            ) if low else "Mock transcription (no SARVAM_API_KEY set).",
        )


# ===========================================================================
# Bulbul TTS
# ===========================================================================
class BulbulTTS:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def is_live(self) -> bool:
        return self.settings.sarvam_live

    def synthesize(
        self, text: str, *, language: str = "en"
    ) -> tuple[str, str, bool, str | None]:
        """Return (audio_base64, mime_type, is_mock, message)."""
        text = (text or "").strip()
        if not text:
            return "", "audio/wav", True, "Nothing to speak."

        # Bulbul caps input length; chunking-and-concatenating would need
        # audio splicing, which is out of scope for an MVP. Truncating at a
        # sentence boundary and saying so is more honest than silent cutoff.
        spoken = text
        truncated = False
        if len(spoken) > 1500:
            cut = spoken[:1500]
            boundary = max(cut.rfind("। "), cut.rfind(". "), cut.rfind("\n"))
            spoken = cut[: boundary + 1] if boundary > 600 else cut
            truncated = True

        if not self.is_live:
            audio = _synth_wav(spoken)
            return (
                base64.b64encode(audio).decode("ascii"), "audio/wav", True,
                "Mock audio (no SARVAM_API_KEY set) — placeholder tones, not speech."
                + (" Text was truncated for length." if truncated else ""),
            )

        try:
            s = self.settings
            url = f"{s.sarvam_base_url.rstrip('/')}{s.tts_path}"
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    url,
                    headers={
                        "api-subscription-key": s.sarvam_api_key or "",
                        "Content-Type": "application/json",
                    },
                    json={
                        "inputs": [spoken],
                        "target_language_code": _SARVAM_LANG.get(language, "en-IN"),
                        "speaker": s.bulbul_speaker,
                        "model": s.bulbul_model,
                        "speech_sample_rate": s.bulbul_sample_rate,
                        # Slightly slower than default: these are procedural
                        # instructions with form numbers in them, and a citizen
                        # may be writing them down.
                        "pace": s.bulbul_pace,
                        "enable_preprocessing": True,
                    },
                )
                resp.raise_for_status()
                audios = resp.json().get("audios") or []

            if not audios:
                raise ValueError("Bulbul returned no audio")

            return (
                audios[0], "audio/wav", False,
                "Text was truncated for length." if truncated else None,
            )

        except Exception as exc:  # noqa: BLE001
            logger.error("Bulbul TTS failed: %s", exc)
            # Degrade to the placeholder tone rather than returning an error:
            # the text answer is already on screen and is the baseline
            # deliverable, so audio failure must not break the response.
            audio = _synth_wav(spoken)
            return (
                base64.b64encode(audio).decode("ascii"), "audio/wav", True,
                "Live speech synthesis is unavailable; playing placeholder audio. "
                "The written answer above is complete.",
            )


# Module-level singletons; both clients are stateless and cheap.
_stt: SaarasSTT | None = None
_tts: BulbulTTS | None = None


def get_stt(settings: Settings | None = None) -> SaarasSTT:
    global _stt
    if _stt is None:
        _stt = SaarasSTT(settings)
    return _stt


def get_tts(settings: Settings | None = None) -> BulbulTTS:
    global _tts
    if _tts is None:
        _tts = BulbulTTS(settings)
    return _tts
