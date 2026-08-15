"""Sarvam Vision (Document AI) client with a hard 10-page splitter.

THE CONSTRAINT THAT SHAPES THIS MODULE
--------------------------------------
Sarvam Document AI rejects any request over 10 pages with
`400 invalid_request_error`. The cap is per-request and is NOT raised by
upgrading plan tier — Sarvam's own docs say to split client-side. There is also
a 50 MB per-file limit.

So every PDF is split into <=10-page batches before upload, digitised batch by
batch, and stitched back together with page numbers preserved. A 68-page form
becomes 7 requests, not one failure.

Results are cached on disk by (file content hash + page range), because
digitisation is billed per page (Rs 1.5/page at time of writing) and a
re-ingest must not re-bill work already done.

Mock mode produces realistic form-like text rather than placeholder filler, so
the ingest -> chunk -> retrieve path can be exercised end to end without a key
and without spending anything.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import re
from dataclasses import dataclass, field

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class PageResult:
    page_number: int
    text: str
    # 'md' or 'html' — whichever output_format was requested.
    content_format: str = "md"


@dataclass
class DocumentResult:
    """One source document, reassembled from however many batches it took."""

    source_path: str
    document_name: str
    pages: list[PageResult] = field(default_factory=list)
    page_count: int = 0
    batches: int = 0
    is_mock: bool = False
    from_cache: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.pages)

    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


# ===========================================================================
# PDF splitting
# ===========================================================================
def count_pdf_pages(path: pathlib.Path) -> int:
    """Page count without loading the whole document."""
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required to split PDFs under Sarvam's 10-page cap. "
            "pip install pypdf"
        ) from exc


def split_pdf(
    path: pathlib.Path, out_dir: pathlib.Path, max_pages: int = 10,
    max_bytes: int = 50 * 1024 * 1024,
) -> list[tuple[pathlib.Path, int, int]]:
    """Split into <=max_pages batches.

    Returns [(batch_path, first_page, last_page), ...] with 1-based inclusive
    page numbers, so a caller can map extracted text back to real page numbers
    in the original document.

    A batch that still exceeds max_bytes (a single scanned page can) is split
    further, down to one page per file. If even one page is too large, it is
    reported rather than silently skipped.
    """
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(str(path))
    total = len(reader.pages)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)[:80]

    batches: list[tuple[pathlib.Path, int, int]] = []

    def write_range(first: int, last: int) -> pathlib.Path:
        writer = PdfWriter()
        for i in range(first, last + 1):
            writer.add_page(reader.pages[i])
        out = out_dir / f"{stem}__p{first + 1}-{last + 1}.pdf"
        with open(out, "wb") as fh:
            writer.write(fh)
        return out

    start = 0
    while start < total:
        end = min(start + max_pages - 1, total - 1)
        batch_path = write_range(start, end)

        # Enforce the size cap by halving the range until it fits.
        while batch_path.stat().st_size > max_bytes and end > start:
            batch_path.unlink(missing_ok=True)
            end = start + max(0, (end - start) // 2)
            batch_path = write_range(start, end)

        if batch_path.stat().st_size > max_bytes:
            logger.warning(
                "%s page %d is %d MB, over the %d MB per-file limit; skipping.",
                path.name, start + 1, batch_path.stat().st_size // (1024 * 1024),
                max_bytes // (1024 * 1024),
            )
            batch_path.unlink(missing_ok=True)
            start = end + 1
            continue

        batches.append((batch_path, start + 1, end + 1))
        start = end + 1

    logger.info(
        "split %s (%d pages) into %d batch(es) of <=%d pages",
        path.name, total, len(batches), max_pages,
    )
    return batches


# ===========================================================================
# Mock digitisation
# ===========================================================================
def _mock_pages(name: str, first: int, last: int) -> list[PageResult]:
    """Realistic form-shaped output.

    Parivahan form filenames encode the form number and category (e.g.
    "20_Vehicles Related_Form 20_40KB_pdf_FORM-20.pdf"), so the mock derives a
    plausible heading from the actual filename instead of emitting lorem ipsum.
    That keeps mock-mode retrieval behaviour close to live behaviour.
    """
    m = re.search(r"FORM[-_ ]?([0-9]{1,2}[A-G]?)", name, re.IGNORECASE)
    form_no = m.group(1).upper() if m else "?"
    category = "Vehicles Related"
    for cat in ("Driving License", "Vehicles Related", "Permit Related",
                "Motor vehicles Dealer Related", "Vehicle Recall"):
        if cat.lower().replace(" ", "") in name.lower().replace(" ", "").replace("_", ""):
            category = cat
            break

    pages = []
    for p in range(first, last + 1):
        pages.append(PageResult(
            page_number=p,
            text=(
                f"# FORM {form_no}\n\n"
                f"**Category:** {category}  \n"
                f"**Source:** Central Motor Vehicles Rules, 1989 (prescribed form)\n\n"
                f"*(Page {p} — MOCK digitisation. No SARVAM_API_KEY is set, so "
                f"Sarvam Vision was not called. This placeholder preserves the "
                f"form number and category from the filename so the ingest and "
                f"retrieval path can be exercised; it is not the real form text.)*\n\n"
                f"## Fields commonly present on this form\n"
                f"- Name of applicant\n"
                f"- Address of applicant\n"
                f"- Registration mark / licence particulars\n"
                f"- Declaration and signature\n"
                f"- Office endorsement\n"
            ),
            content_format="md",
        ))
    return pages


# ===========================================================================
# Client
# ===========================================================================
class SarvamVision:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.cache_dir = pathlib.Path(self.settings.vision_cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_live(self) -> bool:
        return self.settings.vision_live

    # -------------------------------------------------- cache
    def _cache_key(self, data: bytes, first: int, last: int) -> str:
        h = hashlib.sha256(data).hexdigest()[:24]
        mode = "live" if self.is_live else "mock"
        return f"{h}_p{first}-{last}_{self.settings.vision_output_format}_{mode}"

    def _cache_read(self, key: str) -> list[PageResult] | None:
        f = self.cache_dir / f"{key}.json"
        if not f.exists():
            return None
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
            return [PageResult(**p) for p in raw["pages"]]
        except Exception:  # noqa: BLE001
            return None

    def _cache_write(self, key: str, pages: list[PageResult]) -> None:
        try:
            (self.cache_dir / f"{key}.json").write_text(
                json.dumps({"pages": [p.__dict__ for p in pages]},
                           ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("vision cache write failed: %s", exc)

    # -------------------------------------------------- one batch
    def digitise_batch(
        self, pdf_bytes: bytes, *, filename: str, first_page: int, last_page: int
    ) -> list[PageResult]:
        n_pages = last_page - first_page + 1
        if n_pages > self.settings.vision_max_pages:
            # Guard rather than let the API 400: the splitter should have
            # prevented this, so reaching here is a bug worth surfacing.
            raise ValueError(
                f"batch has {n_pages} pages, over Sarvam's "
                f"{self.settings.vision_max_pages}-page cap"
            )
        if len(pdf_bytes) > self.settings.vision_max_file_bytes:
            raise ValueError(
                f"batch is {len(pdf_bytes) // (1024 * 1024)} MB, over the "
                f"{self.settings.vision_max_file_bytes // (1024 * 1024)} MB limit"
            )

        key = self._cache_key(pdf_bytes, first_page, last_page)
        cached = self._cache_read(key)
        if cached is not None:
            return cached

        if not self.is_live:
            pages = _mock_pages(filename, first_page, last_page)
            self._cache_write(key, pages)
            return pages

        s = self.settings
        url = f"{s.sarvam_base_url.rstrip('/')}{s.vision_digitise_path}"
        try:
            with httpx.Client(timeout=180.0) as client:
                resp = client.post(
                    url,
                    headers={"api-subscription-key": s.sarvam_api_key or ""},
                    files={"file": (filename, pdf_bytes, "application/pdf")},
                    data={
                        "language": s.vision_language,
                        "output_format": s.vision_output_format,
                    },
                )
                if resp.status_code >= 400:
                    detail = resp.text[:300]
                    try:
                        err = resp.json().get("error", {})
                        detail = f"{err.get('code')}: {err.get('message')}"
                    except Exception:  # noqa: BLE001
                        pass
                    raise RuntimeError(f"HTTP {resp.status_code} {detail}")
                payload = resp.json()

            pages: list[PageResult] = []
            # Page-level data is always included; block structure varies by
            # output_format, so handle both a flat content field and blocks.
            for offset, page in enumerate(payload.get("pages") or []):
                text = page.get("content") or page.get("markdown") or page.get("html") or ""
                if not text and page.get("blocks"):
                    text = "\n".join(
                        b.get("content") or b.get("text") or ""
                        for b in page["blocks"]
                    )
                pages.append(PageResult(
                    page_number=first_page + offset,
                    text=text.strip(),
                    content_format=s.vision_output_format,
                ))

            if not pages:
                raise RuntimeError("Vision returned no pages")

            self._cache_write(key, pages)
            return pages

        except Exception as exc:  # noqa: BLE001
            # Never fabricate document text on failure. An empty result is
            # honest; invented form content would be the worst possible
            # hallucination in a document-checklist tool.
            logger.error("Vision digitise failed for %s p%d-%d: %s",
                         filename, first_page, last_page, exc)
            raise

    # -------------------------------------------------- whole document
    def digitise_document(self, path: pathlib.Path) -> DocumentResult:
        """Split, digitise each batch, reassemble."""
        result = DocumentResult(
            source_path=str(path), document_name=path.name, is_mock=not self.is_live
        )
        try:
            total = count_pdf_pages(path)
            result.page_count = total
        except Exception as exc:  # noqa: BLE001
            result.error = f"unreadable PDF: {exc}"
            return result

        split_dir = self.cache_dir / "_split"
        try:
            batches = split_pdf(
                path, split_dir,
                max_pages=self.settings.vision_max_pages,
                max_bytes=self.settings.vision_max_file_bytes,
            )
        except Exception as exc:  # noqa: BLE001
            result.error = f"split failed: {exc}"
            return result

        result.batches = len(batches)
        errors: list[str] = []

        for batch_path, first, last in batches:
            try:
                pages = self.digitise_batch(
                    batch_path.read_bytes(), filename=path.name,
                    first_page=first, last_page=last,
                )
                result.pages.extend(pages)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"p{first}-{last}: {type(exc).__name__}")
            finally:
                batch_path.unlink(missing_ok=True)

        if errors and not result.pages:
            result.error = "; ".join(errors)
        elif errors:
            # Partial success is reported, not hidden: a checklist built from
            # 6 of 10 pages must be known to be partial.
            logger.warning("%s: %d/%d batches failed (%s)",
                           path.name, len(errors), len(batches), "; ".join(errors))
            result.error = f"partial: {len(errors)}/{len(batches)} batches failed"

        return result

    # -------------------------------------------------- citizen upload
    def digitise_upload(
        self, data: bytes, *, filename: str
    ) -> DocumentResult:
        """Digitise an uploaded file (citizen's own document).

        PDFs are split; images go straight through as a single page.
        """
        result = DocumentResult(
            source_path=f"upload:{filename}", document_name=filename,
            is_mock=not self.is_live,
        )
        if len(data) > self.settings.vision_max_file_bytes:
            result.error = (
                f"file is {len(data) // (1024 * 1024)} MB, over the "
                f"{self.settings.vision_max_file_bytes // (1024 * 1024)} MB limit"
            )
            return result

        is_pdf = filename.lower().endswith(".pdf") or data[:5] == b"%PDF-"
        if not is_pdf:
            try:
                result.pages = self.digitise_batch(
                    data, filename=filename, first_page=1, last_page=1
                )
                result.page_count = 1
                result.batches = 1
            except Exception as exc:  # noqa: BLE001
                result.error = str(exc)[:200]
            return result

        tmp = self.cache_dir / "_upload"
        tmp.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp / re.sub(r"[^A-Za-z0-9_.-]+", "_", filename)[:100]
        tmp_path.write_bytes(data)
        try:
            return self.digitise_document(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)


_vision: SarvamVision | None = None


def get_vision(settings: Settings | None = None) -> SarvamVision:
    global _vision
    if _vision is None:
        _vision = SarvamVision(settings)
    return _vision
