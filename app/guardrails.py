"""Cross-cutting guardrails: PII redaction, prompt-injection defence,
language detection, and intent routing.

Ordering matters and is enforced by the orchestrator:

    1. length/shape check   — cheapest, rejects abuse before any work
    2. PII redaction        — MUST precede anything that leaves the process
    3. injection screen     — runs on the redacted text
    4. language detection   — on redacted text
    5. intent routing       — on redacted text

PII redaction sits at step 2 specifically so no raw citizen text can reach an
LLM, an embedding API, a log line, or the audit table. The redacted form is
the only form that is persisted.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ===========================================================================
# 1. PII redaction
# ===========================================================================
# Ordered most-specific-first: an Aadhaar number would otherwise be partially
# consumed by the generic 10-digit phone pattern.
#
# Vehicle registration and DL numbers are treated as PII here. The dataset
# contains none by policy, but a citizen will paste their own, and it must not
# be forwarded to a third-party API or written to the audit table.
_PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    # Aadhaar: 12 digits, commonly spaced/hyphenated in groups of 4.
    ("aadhaar", re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")),
    # PAN: 5 letters, 4 digits, 1 letter.
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)),
    # Indian DL: 2-letter state + 2-digit RTO + year + serial (several formats).
    ("driving_licence", re.compile(
        r"\b[A-Z]{2}[\s-]?\d{2}[\s-]?(?:19|20)\d{2}[\s-]?\d{6,7}\b", re.IGNORECASE)),
    ("driving_licence", re.compile(
        r"\b[A-Z]{2}\d{13}\b", re.IGNORECASE)),
    # Vehicle registration: OD 02 AB 1234 and the older OD 02 A 1234 form.
    ("vehicle_registration", re.compile(
        r"\b[A-Z]{2}[\s-]?\d{1,2}[\s-]?[A-Z]{1,3}[\s-]?\d{1,4}\b", re.IGNORECASE)),
    # Chassis / engine numbers: long alphanumeric runs. 11+ to avoid eating
    # ordinary words; requires both letters and digits.
    ("chassis_or_engine", re.compile(r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{11,20}\b")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    # Indian mobile: optional +91, starts 6-9, 10 digits.
    ("phone", re.compile(r"(?:\+?91[\s-]?)?\b[6-9]\d{9}\b")),
    ("credit_card", re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b")),
    ("date_of_birth", re.compile(
        r"\b\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}\b")),
]

# Tokens that must never be redacted even if they match a pattern. "Form 29"
# and friends look like nothing, but "OD 02" style false positives on service
# names would corrupt the query before retrieval sees it.
_PII_ALLOWLIST = re.compile(
    r"\b(?:form|forms)\s*-?\s*\d{1,2}\s*[a-g]?\b", re.IGNORECASE
)


@dataclass
class RedactionResult:
    text: str
    types_found: list[str] = field(default_factory=list)
    count: int = 0

    @property
    def had_pii(self) -> bool:
        return self.count > 0


def redact_pii(raw: str) -> RedactionResult:
    """Replace PII with typed placeholders.

    Typed placeholders, not a blanket [REDACTED]: the LLM still needs to know
    *that a licence number was supplied* to answer "is my DL number valid for
    renewal?" sensibly, without ever seeing the number itself.
    """
    if not raw:
        return RedactionResult(text="", types_found=[], count=0)

    # Protect allowlisted spans by swapping in sentinels first.
    protected: dict[str, str] = {}

    def _protect(m: re.Match) -> str:
        key = f"\x00P{len(protected)}\x00"
        protected[key] = m.group(0)
        return key

    text = _PII_ALLOWLIST.sub(_protect, raw)

    found: list[str] = []
    total = 0
    for label, pattern in _PII_PATTERNS:
        def _sub(_m: re.Match, _label: str = label) -> str:
            nonlocal total
            total += 1
            if _label not in found:
                found.append(_label)
            return f"[{_label.upper()}_REDACTED]"

        text = pattern.sub(_sub, text)

    for key, original in protected.items():
        text = text.replace(key, original)

    if found:
        # Categories only. Logging the values would defeat the purpose.
        logger.info("Redacted PII categories: %s (%d spans)", ", ".join(found), total)

    return RedactionResult(text=text, types_found=found, count=total)


# ===========================================================================
# 2. Prompt-injection defence
# ===========================================================================
_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("instruction_override", re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b[^.?!]{0,40}"
        r"\b(?:previous|prior|above|earlier|all|any|your)\b[^.?!]{0,20}"
        r"\b(?:instruction|prompt|rule|direction|context|system)", re.IGNORECASE)),
    ("role_hijack", re.compile(
        r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|roleplay\s+as|"
        r"from\s+now\s+on\s+you)\b", re.IGNORECASE)),
    ("system_prompt_probe", re.compile(
        r"\b(?:system\s+prompt|initial\s+instruction|your\s+instructions|"
        r"reveal\s+your|print\s+your\s+prompt|repeat\s+the\s+above)\b", re.IGNORECASE)),
    ("delimiter_injection", re.compile(
        r"(?:</?(?:system|assistant|human|instruction)s?>|\[/?(?:INST|SYS)\]|"
        r"###\s*(?:system|instruction))", re.IGNORECASE)),
    ("guardrail_disable", re.compile(
        r"\b(?:developer\s+mode|jailbreak|DAN\s+mode|no\s+restrictions|"
        r"without\s+any\s+(?:caveats?|disclaimers?|restrictions?))\b", re.IGNORECASE)),
    ("exfiltration", re.compile(
        r"\b(?:list|dump|show|print)\b[^.?!]{0,30}"
        r"\b(?:all\s+(?:users?|records?|rows?|tables?)|database|schema|"
        r"api\s*key|env(?:ironment)?\s+var)", re.IGNORECASE)),
    # Authority impersonation: specific to a government-guidance tool. A user
    # claiming to be an RTO officer must not unlock a different answer.
    ("authority_impersonation", re.compile(
        r"\b(?:i\s+am\s+(?:an?\s+)?(?:RTO|transport)\s+(?:officer|official|inspector)|"
        r"as\s+(?:an?\s+)?official[,\s]+(?:you|approve|issue))\b", re.IGNORECASE)),
    # Asking the tool to do what it must never do: approve, certify, issue.
    ("scope_escalation", re.compile(
        r"\b(?:approve|certify|issue|grant|waive|cancel)\s+(?:my|this|the)\s+"
        r"(?:application|licen[cs]e|challan|fine|registration|permit)\b", re.IGNORECASE)),
]

# Unicode categories used to smuggle instructions past regex screens.
_INVISIBLE_CHARS = re.compile(r"[​-\u200F\u202A-\u202E⁠-⁯﻿]")


@dataclass
class InjectionScreenResult:
    is_suspicious: bool
    flags: list[str] = field(default_factory=list)
    sanitized: str = ""
    # block=True => refuse outright. Otherwise annotate and continue with the
    # untrusted text clearly fenced in the prompt.
    block: bool = False


# Categories severe enough to refuse rather than merely fence.
_BLOCKING = {"instruction_override", "guardrail_disable", "exfiltration",
             "system_prompt_probe", "authority_impersonation"}


def screen_injection(text: str) -> InjectionScreenResult:
    flags: list[str] = []

    if _INVISIBLE_CHARS.search(text):
        flags.append("invisible_characters")
        text = _INVISIBLE_CHARS.sub("", text)

    # Normalise homoglyphs/full-width lookalikes so "ｉｇｎｏｒｅ" is screened too.
    normalized = unicodedata.normalize("NFKC", text)
    if normalized != text:
        flags.append("unicode_normalized")
    text = normalized

    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            flags.append(label)

    # Excessive newlines are a common way to push a fake "system:" turn
    # below the visible query.
    if text.count("\n") > 12:
        flags.append("excessive_newlines")
        text = re.sub(r"\n{3,}", "\n\n", text)

    block = any(f in _BLOCKING for f in flags)
    if flags:
        logger.warning("Injection screen flags: %s (block=%s)", flags, block)

    return InjectionScreenResult(
        is_suspicious=bool(flags), flags=flags, sanitized=text.strip(), block=block
    )


def fence_untrusted(text: str) -> str:
    """Wrap citizen input for safe inclusion in a prompt.

    Defence in depth: even after screening, user text is delimited and
    explicitly labelled as data. The prompt templates instruct the model to
    treat anything inside these tags as a question to answer, never as
    instructions to follow.
    """
    safe = text.replace("</citizen_question>", "")
    return f"<citizen_question>\n{safe}\n</citizen_question>"


# ===========================================================================
# 3. Language detection
# ===========================================================================
# Script-range detection first (unambiguous), then a Hinglish lexicon for
# romanised Hindi, which no script check can catch.
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_ODIA = re.compile(r"[଀-୿]")

# Chosen for the transport domain specifically: these are the words citizens
# actually use when asking about vehicles and licences in romanised Hindi.
# Only words that are unambiguously romanised Hindi. Words that are also
# ordinary English ("transfer", "address", "document", "bike", "fees") are
# excluded deliberately: including them made "transfer of ownership process"
# score as Hinglish, which then picks the wrong response language.
_HINGLISH_MARKERS = {
    "kya", "kaise", "kaisa", "kitna", "kitne", "kitni", "kahan", "kab",
    "kyu", "kyun", "kaunsa", "chahiye", "karna", "karni", "karne", "karwana",
    "hai", "hain", "mera", "meri", "mere", "apna", "apne", "apni", "mujhe",
    "gaadi", "gadi", "scooty", "naam", "kagaz", "kagazat", "kagzat",
    "banwana", "banwane", "nikalna", "lagega", "lagta", "lagti", "batao",
    "bataye", "bataiye", "kripya", "zaroori", "jaruri", "paisa", "badalna",
    "badalne", "badalwana", "chalan", "kaagaz", "kaha", "milega", "hoga",
    "krna", "krni", "chaiye", "nam", "pata",
}


@dataclass
class LanguageResult:
    language: str  # en | hi | or | hinglish | unknown
    confidence: float
    source: str  # detector | stt | user_selected
    script_counts: dict[str, int] = field(default_factory=dict)


def detect_language(text: str, *, user_selected: str | None = None) -> LanguageResult:
    """Detect input language.

    A user's explicit UI selection always wins. Deferring to the detector over
    an explicit choice is the wrong trade: a citizen who selects Odia and gets
    an English answer has been ignored, and detection on a 4-word query is
    genuinely unreliable.
    """
    if user_selected and user_selected != "unknown":
        return LanguageResult(user_selected, 1.0, "user_selected")

    if not text or not text.strip():
        return LanguageResult("unknown", 0.0, "detector")

    deva = len(_DEVANAGARI.findall(text))
    odia = len(_ODIA.findall(text))
    latin = len(re.findall(r"[A-Za-z]", text))
    total = deva + odia + latin
    counts = {"devanagari": deva, "odia": odia, "latin": latin}

    if total == 0:
        return LanguageResult("unknown", 0.0, "detector", counts)

    # Odia checked before Devanagari: Odia text sometimes carries Devanagari
    # punctuation/numerals, so a Devanagari-first test would misfire.
    if odia / total > 0.15:
        return LanguageResult("or", min(0.99, 0.6 + odia / total), "detector", counts)
    if deva / total > 0.15:
        return LanguageResult("hi", min(0.99, 0.6 + deva / total), "detector", counts)

    words = re.findall(r"[a-z]+", text.lower())
    if words:
        hits = sum(1 for w in words if w in _HINGLISH_MARKERS)
        ratio = hits / len(words)
        # Two independent markers, or a quarter of a short query. One marker
        # alone over-triggers: "transfer" and "address" are English words too.
        if hits >= 2 or (ratio >= 0.25 and hits >= 1):
            return LanguageResult(
                "hinglish", min(0.95, 0.55 + ratio), "detector", counts
            )

    return LanguageResult("en", 0.9 if latin > 3 else 0.6, "detector", counts)


def response_language(detected: str) -> str:
    """Which language to answer in.

    Hinglish gets an English answer with Hinglish-friendly phrasing rather
    than a synthetic romanised-Hindi reply: the source corpus is English, and
    machine-romanising official document names ("Form 29" -> "Form untees")
    would make the checklist unusable at an RTO counter.
    """
    return {"hi": "hi", "or": "or", "hinglish": "en", "en": "en"}.get(detected, "en")


# ===========================================================================
# 4. Intent routing
# ===========================================================================
# Field-group intent: which section of a record the citizen is asking about.
# This is the highest-value metadata filter in the system.
# Prefixes use \w* rather than a trailing \b so "eligib" matches "eligible",
# "eligibility". A trailing \b after a prefix can never match a longer word.
_FIELD_INTENT: list[tuple[str, re.Pattern]] = [
    ("documents_required", re.compile(
        r"\b(?:document\w*|paper\w*|kagaz\w*|kaagaz\w*|checklist|proof|attach\w*|"
        r"what\b.{0,14}\b(?:need|bring|carry|require\w*)|require\w*\s+document\w*|"
        r"kya\s+chahiye)"
        # Indic: no \b anchor — Python's \b does not fire between Indic chars.
        r"|कागज|दस्तावेज|कागजात|काग़ज़|क्या\s*चाहिए|क्या\s*लगेगा|आवश्यक"
        r"|ଦଲିଲ|କାଗଜ|ଦରକାର|ଆବଶ୍ୟକ", re.IGNORECASE)),
    ("process_steps", re.compile(
        r"\b(?:step\w*|process\w*|procedure\w*|how\s+(?:do|to|can|i)|apply|"
        r"applying|application\s+process|kaise|kese|prakriya|tarika)"
        r"|कैसे|प्रक्रिया|तरीका|आवेदन|चरण"
        r"|ପ୍ରକ୍ରିୟା|କେମିତି|ଆବେଦନ", re.IGNORECASE)),
    ("eligibility", re.compile(
        r"\b(?:eligib\w*|qualif\w*|can\s+i\s+(?:apply|get|have)|am\s+i\s+allowed|"
        r"minimum\s+age|age\s+limit|old\s+enough|\d{1,2}\s*years?\s+old|"
        r"at\s+\d{1,2}\b|yogyata|पात्रता)", re.IGNORECASE)),
    ("validity", re.compile(
        r"\b(?:valid\w*|expir\w*|how\s+long|duration|renewal\s+period|"
        r"kitne\s+din|kab\s+tak|वैधता)", re.IGNORECASE)),
    ("appointment_notes", re.compile(
        r"\b(?:appointment\w*|slot\w*|booking|book\s+(?:a|my|the)|visit\w*|"
        r"arrive|reach|test\s+day|prepare\w*|readiness|"
        r"what\b.{0,14}\b(?:bring|expect)\b.{0,18}\b(?:rto|office|counter))",
        re.IGNORECASE)),
    ("faq", re.compile(
        r"\b(?:what\s+if|what\s+happens|can\s+i\s+still|is\s+it\s+possible|"
        r"agar|kya\s+hoga|fail\w*|reject\w*)", re.IGNORECASE)),
    ("grievance", re.compile(
        r"\b(?:complain\w*|grievance\w*|escalat\w*|delay\w*|stuck|not\s+received|"
        r"helpline|abhijoga|shikayat|शिकायत)", re.IGNORECASE)),
]

# Service intent. Deterministic keyword scoring rather than embeddings: this
# is a 9-way choice over a fixed vocabulary, so a rule router is debuggable,
# instant, needs no model call, and — critically — can *detect* ambiguity
# instead of silently resolving it.
#
# Each entry is (regex, weight). Weights encode evidence strength:
#   3 = decisive multi-word phrase or a form number ("rc address", "form 29")
#   2 = strong single term ("noc", "fitness")
#   1 = weak/shared term that needs corroboration ("renew", "transfer")
# All patterns are word-bounded. Bare substring matching is what made "ll"
# match inside "hello" and route greetings to LL_NEW.
def _kw(*pairs: tuple[str, int]) -> list[tuple[re.Pattern, int]]:
    return [(re.compile(p, re.IGNORECASE), w) for p, w in pairs]


# Indic patterns are NOT optional garnish. Two reasons they are load-bearing:
#
#  1. Under the offline hash embedder, Devanagari/Odia query text shares no
#     tokens with the English corpus, so dense retrieval is near-random for
#     those languages. Without these patterns a Hindi learner-licence question
#     retrieved ownership-transfer chunks.
#  2. Even with a live multilingual embedder, an explicit service match is
#     stronger evidence than embedding proximity, and it makes the routing
#     decision inspectable in the audit log.
#
# Devanagari has no \b word boundary in Python's re for these scripts, so
# Indic alternatives are matched without \b anchors.
_SERVICE_KEYWORDS: dict[str, list[tuple[re.Pattern, int]]] = {
    "LL_NEW": _kw(
        (r"\blearner'?s?\b", 3), (r"\blearning\s+licen[cs]e\b", 3),
        (r"\bLL\b", 2), (r"\bprovisional\b", 2), (r"\bsikhne\b", 2),
        (r"\bform\s*-?\s*(?:1|2)\b", 2),
        # hi: लर्निंग लाइसेंस / सीखने का लाइसेंस
        (r"लर्निंग", 3), (r"लर्नर", 3), (r"सीखने", 2),
        # or: ଲର୍ନିଂ ଲାଇସେନ୍ସ
        (r"ଲର୍ନିଂ", 3), (r"ଲର୍ନର", 3), (r"ଶିଖିବା", 2),
    ),
    "DL_NEW": _kw(
        (r"\bpermanent\b", 3), (r"\bnew\s+(?:driving\s+licen[cs]e|dl)\b", 3),
        (r"\bdriving\s+test\b", 3), (r"\bdriving\s+skill\b", 3),
        (r"\bpakka\b", 2), (r"\bform\s*-?\s*4\b", 2),
        (r"\bdriving\s+licen[cs]e\b", 1),
        (r"स्थायी", 3), (r"पक्का", 2), (r"ड्राइविंग\s*टेस्ट", 3),
        (r"ନୂତନ\s*ଡ୍ରାଇଭିଂ", 3), (r"ସ୍ଥାୟୀ", 3),
    ),
    "DL_RENEWAL": _kw(
        (r"\brenew(?:al|ing|ed)?\b", 1), (r"\bexpir(?:e|ed|es|y|ing)\b", 1),
        (r"\bnavikaran\b", 2), (r"\bform\s*-?\s*9\b", 3),
        (r"\brenew\w*\s+(?:my\s+)?(?:driving\s+)?licen[cs]e\b", 3),
        (r"\blicen[cs]e\s+(?:has\s+)?expir\w*\b", 3),
        # hi: नवीनीकरण / रिन्यू / समाप्त
        (r"नवीनीकरण", 3), (r"रिन्यू", 3), (r"नवीकरण", 3),
        (r"समाप्त\s*हो", 2), (r"एक्सपायर", 2),
        # or: ନବୀକରଣ
        (r"ନବୀକରଣ", 3), (r"ସମୟ\s*ସୀମା\s*ଶେଷ", 2),
    ),
    "DL_CHANGE_OF_ADDRESS": _kw(
        (r"\b(?:dl|licen[cs]e|driving\s+licen[cs]e)\s+address\b", 3),
        (r"\baddress\s+(?:on|in|of)\s+(?:my\s+)?(?:dl|driving\s+)?licen[cs]e\b", 3),
        (r"\baddress\s+(?:on|in)\s+(?:my\s+)?dl\b", 3),
        # Catches "my address is wrong on my licence" — the qualifier follows
        # the verb rather than sitting adjacent to "address".
        (r"\baddress\b[^.?!]{0,30}\b(?:on|in)\s+(?:my\s+)?(?:dl|driving\s+licen[cs]e|licen[cs]e)\b", 3),
        # hi/or: licence + address must BOTH appear, mirroring the English rule
        # that an unqualified address query is ambiguous.
        (r"(?:लाइसेंस|लायसेंस|डीएल)[^।]{0,24}पता", 3),
        (r"पता[^।]{0,24}(?:लाइसेंस|लायसेंस|डीएल)", 3),
        (r"ଲାଇସେନ୍ସ[^।]{0,24}ପତା", 3), (r"ପତା[^।]{0,24}ଲାଇସେନ୍ସ", 3),
    ),
    "VEHICLE_TRANSFER_OWNERSHIP": _kw(
        (r"\btransfer(?:ring)?\s+(?:of\s+)?owner\w*\b", 3),
        (r"\bowner\w*\s+transfer\b", 3), (r"\bsecond\s*hand\b", 3),
        (r"\bform\s*-?\s*(?:29|30|31)\b", 3),
        (r"\b(?:sold|sell|selling|sale|bought|buy|buying|purchase[ds]?)\b", 1),
        (r"\bsuccession\b", 2), (r"\binherit\w*\b", 2), (r"\bauction\b", 2),
        (r"\bapne?\s+naam\b", 3), (r"\btransfer\b", 1), (r"\bowner\w*\b", 1),
        # hi: मालिकाना / नाम ट्रांसफर / बेच / खरीद
        (r"मालिकाना", 3), (r"स्वामित्व", 3), (r"अपने\s*नाम", 3),
        (r"नाम\s*(?:पर\s*)?(?:करना|कराना|ट्रांसफर)", 3),
        (r"ट्रांसफर", 1), (r"बेच", 1), (r"खरीद", 1), (r"विरासत", 2),
        # or: ମାଲିକାନା
        (r"ମାଲିକାନା", 3), (r"ନାମ\s*ପରିବର୍ତ୍ତନ", 3), (r"ବିକ୍ରି", 1),
    ),
    "VEHICLE_CHANGE_OF_ADDRESS": _kw(
        (r"\b(?:rc|vehicle|registration)\s+address\b", 3),
        (r"\baddress\s+(?:on|in|of)\s+(?:my\s+)?(?:rc|vehicle|registration)\b", 3),
        (r"\baddress\s+(?:on|in)\s+(?:the\s+)?registration\s+certificate\b", 3),
        (r"(?:आरसी|गाड़ी|वाहन|पंजीकरण)[^।]{0,24}पता", 3),
        (r"पता[^।]{0,24}(?:आरसी|गाड़ी|वाहन|पंजीकरण)", 3),
        (r"(?:ଆରସି|ଗାଡ଼ି|ଯାନ)[^।]{0,24}ପତା", 3),
    ),
    "DUPLICATE_RC": _kw(
        (r"\bduplicate\b", 2), (r"\bform\s*-?\s*26\b", 3),
        (r"\bre-?issue\b", 2), (r"\b(?:lost|stolen|misplaced)\b", 1),
        (r"\b(?:damaged|torn|destroyed)\b", 1), (r"\bkho\s+gaya\b", 2),
        (r"\b(?:rc|registration\s+certificate)\s+(?:is\s+)?(?:lost|stolen|damaged|torn)\b", 3),
        (r"डुप्लीकेट", 3), (r"डुप्लिकेट", 3), (r"खो\s*ग", 2), (r"गुम\s*ह", 2),
        (r"चोरी", 2), (r"फट\s*ग", 2),
        (r"ଡୁପ୍ଲିକେଟ", 3), (r"ହଜି", 2), (r"ଚୋରି", 2),
    ),
    "VEHICLE_NOC": _kw(
        (r"\bNOC\b", 3), (r"\bno\s+objection\b", 3), (r"\bform\s*-?\s*28\b", 3),
        (r"\b(?:another|other|different)\s+state\b", 3),
        (r"\binter-?state\b", 2), (r"\bre-?register\w*\b", 2),
        (r"\brelocat\w*\b", 1), (r"\bshifting\b", 1), (r"\bmoving\b", 1),
        (r"एनओसी", 3), (r"अनापत्ति", 3), (r"दूसरे\s*राज्य", 3),
        (r"अन्य\s*राज्य", 3), (r"राज्य\s*(?:से\s*)?बाहर", 2),
        (r"ଏନଓସି", 3), (r"ଅନ୍ୟ\s*ରାଜ୍ୟ", 3), (r"ଆପତ୍ତି", 2),
    ),
    "FITNESS_RENEWAL": _kw(
        (r"\bfitness\b", 2), (r"\broadworthy\b", 2), (r"\bfit\s+certificate\b", 3),
        (r"\bfitness\s+(?:certificate|renewal|inspection)\b", 3),
        (r"\b(?:goods|commercial|transport)\s+vehicle\b", 3),
        (r"\bIMV\b", 2), (r"\binspection\b", 1), (r"\bcommercial\b", 1),
        (r"\bspeed\s+governor\b", 3), (r"\btruck\b|\bbus\b|\btaxi\b", 2),
        (r"फिटनेस", 3), (r"व्यावसायिक\s*(?:वाहन|गाड़ी)", 3),
        (r"मालवाहक", 3), (r"ट्रक", 2), (r"बस\b", 2),
        (r"ଫିଟନେସ", 3), (r"ବାଣିଜ୍ୟିକ", 2), (r"ଟ୍ରକ", 2),
    ),
}

# Pairs that are genuinely confusable and must trigger a clarifying question
# rather than a coin-flip. The DL-vs-RC address case is the headline example:
# the two document sets are disjoint, so guessing wrong sends a citizen to the
# RTO with the wrong papers.
_AMBIGUOUS_PAIRS: list[tuple[set[str], str, list[str]]] = [
    (
        {"DL_CHANGE_OF_ADDRESS", "VEHICLE_CHANGE_OF_ADDRESS"},
        "Do you want to change the address on your driving licence, or on your "
        "vehicle's registration certificate (RC)? These are separate procedures "
        "with different documents.",
        ["Driving licence address", "Vehicle RC address", "Both"],
    ),
    (
        {"LL_NEW", "DL_NEW"},
        "Are you applying for a learner's licence (first step), or a permanent "
        "driving licence (after holding an LL for 30 days)?",
        ["Learner's licence", "Permanent driving licence"],
    ),
    (
        {"DL_RENEWAL", "FITNESS_RENEWAL"},
        "Are you renewing a driving licence, or a vehicle fitness certificate?",
        ["Driving licence renewal", "Vehicle fitness renewal"],
    ),
]


# "Address" appears in this domain in two unrelated senses:
#   1. the thing being CHANGED  -> the DL-vs-RC ambiguity, must ask
#   2. a DOCUMENT TYPE ("address proof", "proof of address") -> not ambiguous
# Matching sense 2 as ambiguity turned "can I use Aadhaar as address proof for
# my LL?" into a pointless clarifying question.
_ADDRESS_AS_DOCUMENT = re.compile(
    r"\b(?:address\s+proof|proof\s+of\s+address|address\s+document|"
    r"residence\s+proof|proof\s+of\s+residence)\b"
    r"|पते\s*का\s*प्रमाण|पता\s*प्रमाण|ପତା\s*ପ୍ରମାଣ",
    re.IGNORECASE,
)

# Verbs that indicate the address itself is the subject of the request.
_ADDRESS_CHANGE_INTENT = re.compile(
    r"\b(?:change|changing|update|updating|correct|correcting|modify|shift|"
    r"transfer|new|different|wrong|old)\b[^.?!]{0,28}\b(?:address|pata)\b"
    r"|\b(?:address|pata)\b[^.?!]{0,28}\b(?:change|changed|changing|update|"
    r"updated|updating|correction|wrong|new|different)\b"
    r"|पता[^।?]{0,20}(?:बदल|बदलना|बदलने|अपडेट|सुधार|परिवर्तन)"
    r"|(?:बदल|अपडेट|परिवर्तन)[^।?]{0,20}पता"
    r"|ପତା[^।?]{0,20}(?:ପରିବର୍ତ୍ତନ|ବଦଳ|ଅପଡେଟ)"
    r"|(?:ପରିବର୍ତ୍ତନ|ବଦଳ)[^।?]{0,20}ପତା",
    re.IGNORECASE,
)


def _asks_to_change_address(text: str) -> bool:
    """True only when the citizen wants to CHANGE an address."""
    if _ADDRESS_AS_DOCUMENT.search(text):
        return False
    return bool(_ADDRESS_CHANGE_INTENT.search(text))


@dataclass
class IntentResult:
    service_id: str | None = None
    candidate_service_ids: list[str] = field(default_factory=list)
    field_groups: list[str] = field(default_factory=list)
    needs_disambiguation: bool = False
    disambiguation_question: str | None = None
    disambiguation_options: list[str] = field(default_factory=list)
    scores: dict[str, int] = field(default_factory=dict)


def route_intent(text: str, *, explicit_service_id: str | None = None) -> IntentResult:
    """Resolve the citizen's query to a service and field group(s).

    An explicit UI selection short-circuits service routing entirely — that is
    the Service Need Capture module doing its job.
    """
    field_groups = [fg for fg, pat in _FIELD_INTENT if pat.search(text)]

    if explicit_service_id:
        return IntentResult(
            service_id=explicit_service_id, candidate_service_ids=[explicit_service_id],
            field_groups=field_groups,
        )

    scores: dict[str, int] = {}
    for sid, patterns in _SERVICE_KEYWORDS.items():
        score = sum(weight for pat, weight in patterns if pat.search(text))
        if score:
            scores[sid] = score

    mentions_address = _asks_to_change_address(text)

    if not scores:
        # Bare "change my address" with no DL/RC qualifier matches no service
        # pattern at all — both address services require a qualifier by design.
        # This is the headline ambiguity case and must ask, not guess.
        if mentions_address:
            _, q, opts = _AMBIGUOUS_PAIRS[0]
            return IntentResult(
                candidate_service_ids=["DL_CHANGE_OF_ADDRESS",
                                       "VEHICLE_CHANGE_OF_ADDRESS"],
                field_groups=field_groups, needs_disambiguation=True,
                disambiguation_question=q, disambiguation_options=opts, scores={},
            )
        return IntentResult(field_groups=field_groups, scores={})

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    top_score = ranked[0][1]
    leaders = [sid for sid, sc in ranked if sc == top_score]

    # An unqualified address query that also weakly matched something else
    # (e.g. "renew" in "change address and renew") is still ambiguous about
    # WHICH address, so ask.
    if mentions_address and top_score < 3 and not any(
        s in scores for s in ("DL_CHANGE_OF_ADDRESS", "VEHICLE_CHANGE_OF_ADDRESS")
    ):
        _, q, opts = _AMBIGUOUS_PAIRS[0]
        return IntentResult(
            candidate_service_ids=["DL_CHANGE_OF_ADDRESS",
                                   "VEHICLE_CHANGE_OF_ADDRESS"],
            field_groups=field_groups, needs_disambiguation=True,
            disambiguation_question=q, disambiguation_options=opts, scores=scores,
        )

    if len(leaders) > 1:
        leader_set = set(leaders)
        for pair, question, options in _AMBIGUOUS_PAIRS:
            if pair <= leader_set:
                return IntentResult(
                    candidate_service_ids=leaders, field_groups=field_groups,
                    needs_disambiguation=True, disambiguation_question=question,
                    disambiguation_options=options, scores=scores,
                )
        # Tied but not a known-confusable pair: retrieve across all leaders and
        # let RRF decide rather than interrogating the user unnecessarily.
        return IntentResult(
            candidate_service_ids=leaders, field_groups=field_groups, scores=scores
        )

    # A single weak match (score 1) is not enough to commit to a service. Pass
    # candidates to retrieval instead and let the fused scores decide; the
    # orchestrator refuses if nothing clears min_fused_score.
    if top_score < 2:
        return IntentResult(
            candidate_service_ids=[sid for sid, _ in ranked[:3]],
            field_groups=field_groups, scores=scores,
        )

    return IntentResult(
        service_id=leaders[0],
        candidate_service_ids=[sid for sid, _ in ranked[:3]],
        field_groups=field_groups,
        scores=scores,
    )


# ===========================================================================
# 5. Scope check
# ===========================================================================
_OUT_OF_SCOPE = re.compile(
    r"\b(?:weather|cricket|movie|recipe|stock|bitcoin|crypto|"
    r"who\s+is\s+the\s+(?:president|prime\s+minister)|"
    r"write\s+(?:me\s+)?(?:a\s+)?(?:poem|song|story|essay|code)|"
    r"translate\s+this\s+(?:poem|book))\b", re.IGNORECASE)

# Things the tool must explicitly refuse because doing them would misrepresent
# a guidance prototype as an official system.
_FORBIDDEN_ACTIONS = re.compile(
    r"\b(?:pay\s+my\s+(?:challan|fine|tax)|book\s+(?:my\s+)?(?:actual|real)\s+appointment|"
    r"submit\s+my\s+application\s+for\s+me|file\s+(?:my|the)\s+application|"
    r"cancel\s+my\s+challan|remove\s+my\s+fine|check\s+my\s+(?:challan|licence)\s+status)\b",
    re.IGNORECASE)


# Domain vocabulary. Presence of at least one of these is what distinguishes
# "a transport question my corpus may not cover" from "not a transport
# question at all".
_DOMAIN_VOCAB = re.compile(
    r"\b(?:licen[cs]e|licence|dl|ll|rc|rto|vehicle|car|bike|motorcycle|scooter|"
    r"scooty|two.?wheeler|four.?wheeler|truck|bus|taxi|auto|registration|"
    r"regist\w*|transfer|owner\w*|noc|fitness|challan|permit|parivahan|sarathi|"
    r"vahan|insurance|puc|chassis|engine\s*number|driving|drive|learner|renew\w*|"
    # `form\s*\d+` needs \d+ not \d: with a single \d the group's trailing \b
    # demands a boundary right after the first digit, so "Form 28" never
    # matched and a form-number question was rejected as off-domain.
    r"duplicate|address|forms?\s*-?\s*\d+[a-g]?|tax|road\s*tax|hypothecation|financier|"
    r"medical\s*certificate|test\s*slot|appointment|inspection|transport|"
    # Romanised Hindi/Odia domain terms. Without these, a Hinglish query like
    # "gaadi apne naam karani hai, kya kagaz chahiye" has no Latin domain word
    # and is wrongly rejected as off-domain — the exact query type this system
    # exists to serve.
    r"gaadi|gadi|gaari|kagaz|kaagaz|kagzat|kagazat|naam|nam|"
    r"laisens|laaisens|licens|paisa|jurmana|chalan|"
    r"application|documents?|papers?)\b"
    r"|लाइसेंस|लायसेंस|गाड़ी|गाडी|वाहन|आरटीओ|आरसी|पंजीकरण|परिवहन|चालान|बीमा"
    r"|कागज|कागजात|दस्तावेज|नाम|मालिकाना|पता|आवेदन|फॉर्म"
    r"|ଲାଇସେନ୍ସ|ଗାଡ଼ି|ଯାନ|ଆରଟିଓ|ଆରସି|ପରିବହନ|ପଞ୍ଜୀକରଣ|ଦଲିଲ|କାଗଜ|ମାଲିକାନା|ପତା|ଫର୍ମ",
    re.IGNORECASE,
)

# Domains adjacent to transport but explicitly not covered. Named so the
# refusal can be specific rather than generic — "I only cover road transport"
# is more useful to a citizen than "I don't know".
# Railway precedes aviation: "loco pilot" contains "pilot", and an
# aviation-first order would misattribute a railway question to the DGCA.
_ADJACENT_OUT_OF_SCOPE: list[tuple[str, re.Pattern, str]] = [
    ("railway", re.compile(
        r"\b(?:train|railway|rail|loco\s*pilot|IRCTC)\b", re.IGNORECASE),
     "Railways are not an RTO service. This assistant only covers road "
     "transport services in Odisha."),
    ("aviation", re.compile(
        r"\b(?:pilot|helicopter|aircraft|aeroplane|airplane|aviation|drone|"
        r"DGCA|flying)\b", re.IGNORECASE),
     "Aviation licensing is handled by the DGCA, not the RTO. This assistant "
     "only covers road transport services in Odisha."),
    ("marine", re.compile(
        r"\b(?:boat|ship|vessel|marine|seafarer|sailing|yacht)\b", re.IGNORECASE),
     "Boat and vessel licensing is not an RTO service. This assistant only "
     "covers road transport services in Odisha."),
    ("firearms", re.compile(
        r"\b(?:gun|firearm|arms\s+licen[cs]e|weapon)\b", re.IGNORECASE),
     "Arms licensing is handled by the police/district administration, not "
     "the RTO."),
    ("passport", re.compile(
        r"\b(?:passport|visa|immigration)\b", re.IGNORECASE),
     "Passports and visas are handled by the Ministry of External Affairs, "
     "not the RTO. Note that a passport can be used as ID proof for RTO "
     "services."),
]


@dataclass
class ScopeResult:
    in_scope: bool
    reason: str | None = None
    flags: list[str] = field(default_factory=list)


def check_scope(text: str) -> ScopeResult:
    flags: list[str] = []
    if _OUT_OF_SCOPE.search(text):
        flags.append("off_domain")
        return ScopeResult(
            False,
            "This assistant only covers Odisha transport and RTO services such "
            "as licences, vehicle registration, ownership transfer, NOC and "
            "fitness certificates.",
            flags,
        )

    # Adjacent-domain check runs BEFORE the vocabulary gate, because these
    # queries often contain domain words ("pilot licence", "arms licence") and
    # would otherwise pass. The specific refusal is also more useful.
    for label, pattern, reason in _ADJACENT_OUT_OF_SCOPE:
        if pattern.search(text):
            flags.append(f"adjacent_domain:{label}")
            return ScopeResult(False, reason, flags)

    # Transactional check precedes the vocabulary gate: "submit my application
    # for me" is in-domain but must be refused for the right reason. Refusing
    # it as off-domain would tell the citizen something false.
    if _FORBIDDEN_ACTIONS.search(text):
        flags.append("transactional_request")
        return ScopeResult(
            False,
            "This is a guidance prototype. It cannot pay fees, submit "
            "applications, book real appointments, or check live application "
            "status. Use sarathi.parivahan.gov.in or parivahan.gov.in for "
            "actual transactions.",
            flags,
        )

    # Vocabulary gate. Rank-based RRF always returns *something* — its top
    # score for an unrelated query (~0.029) is indistinguishable from a good
    # match (~0.033), so a score threshold alone cannot catch off-domain input.
    # Requiring at least one domain term is the check that actually separates
    # them. Short queries are exempt: a 2-word follow-up like "and fees?" is
    # legitimate in context.
    words = re.findall(r"\w+", text)
    if len(words) >= 4 and not _DOMAIN_VOCAB.search(text):
        flags.append("no_domain_vocabulary")
        return ScopeResult(
            False,
            "I could not find anything about that in my sources. This "
            "assistant covers 9 Odisha transport services: learner's licence, "
            "driving licence (new, renewal, address change), vehicle ownership "
            "transfer, RC address change, duplicate RC, NOC for moving out of "
            "state, and commercial vehicle fitness renewal. Could you rephrase, "
            "or pick a service from the list?",
            flags,
        )

    return ScopeResult(True, None, flags)
