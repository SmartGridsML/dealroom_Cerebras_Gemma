from __future__ import annotations

import asyncio
import base64
import html
import re
from dataclasses import dataclass
from datetime import date, timedelta

import fitz  # PyMuPDF
import httpx
from openai import AsyncOpenAI

from .config import Settings
from .parsing import parse_json_object
from .prompts import VISION_INDEX_PROMPT
from .schemas import (
    AnalysisSourceMetadata,
    EvidenceProvenance,
    MarketContext,
    MarketHeadline,
    MarketProfile,
    MarketQuote,
    PreparedSource,
    SourceSegment,
)

SECTION_HINTS = [
    ("Business Overview", r"item\s+1\.?\s+business"),
    ("Risk Factors", r"item\s+1a\.?\s+risk factors"),
    ("Legal Proceedings", r"item\s+3\.?\s+legal proceedings"),
    ("MD&A", r"item\s+7\.?\s+management['`’]s discussion"),
    ("Financial Statements", r"item\s+8\.?\s+financial statements"),
    ("Controls", r"item\s+9a\.?\s+controls"),
]

TERM_HINTS = [
    ("Revenue", r"\brevenue\b"),
    ("Gross Margin", r"\bgross margin\b"),
    ("Major Customers", r"\bmajor customers?\b"),
    ("Customer Concentration", r"\bcustomer concentration\b"),
    ("Litigation", r"\blitigation\b"),
    ("Material Agreement", r"\bmaterial agreements?\b"),
    ("Preferred Stock", r"\bpreferred stock\b"),
    ("Common Stock", r"\bcommon stock\b"),
    ("Convertible Notes", r"\bconvertible notes?\b"),
    ("Stock Options", r"\bstock options?\b"),
]

SUPPORTED_IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
}


@dataclass(frozen=True, slots=True)
class UploadedImageAsset:
    evidence_id: str
    filename: str
    mime_type: str
    data: bytes


class SourcePreparationService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def prepare_pdf_source(self, *, filename: str, pdf_bytes: bytes) -> PreparedSource:
        if not filename.lower().endswith(".pdf"):
            raise ValueError("Only PDF files accepted")
        if len(pdf_bytes) > self.settings.max_pdf_bytes:
            raise ValueError("File too large (max 50MB)")

        try:
            segments, page_count = self._pdf_to_segments(pdf_bytes)
        except Exception as exc:  # pragma: no cover - PyMuPDF specific failures
            raise ValueError(f"PDF processing failed: {exc}") from exc

        document_text = self._join_segments(segments)
        if not document_text.strip():
            raise ValueError("No text extracted from PDF")

        source = AnalysisSourceMetadata(
            mode="pdf",
            title=filename,
            subtitle=f"Uploaded PDF with {page_count} pages",
            pages=page_count,
            status_message=f"Extracted text from {page_count} PDF pages",
            live_context="not_applicable",
        )
        return PreparedSource(
            document_text=document_text,
            source=source,
            company_context="No supplemental company context provided.",
            segments=segments,
        )

    async def prepare_public_company_source(
        self,
        *,
        ticker: str,
        form: str,
        include_live_data: bool,
    ) -> PreparedSource:
        async with httpx.AsyncClient(timeout=30.0) as client:
            company = await self._resolve_company_by_ticker(client, ticker)
            filing = await self._fetch_latest_filing(client, company, form)
            raw_text = await self._fetch_filing_text(client, filing)
            segments, excerpt_labels = self._prepare_filing_excerpt(raw_text)
            excerpt_text = self._join_segments(segments)

            market_context = None
            if include_live_data:
                try:
                    market_context = await self._fetch_market_context(client, company["ticker"])
                except httpx.HTTPError:
                    market_context = None

        if not excerpt_text.strip():
            raise ValueError("Fetched filing contained no readable text")

        source = AnalysisSourceMetadata(
            mode="public_company",
            title=f"{company['name']} ({company['ticker']})",
            subtitle=f"Latest {filing['form']} filed {filing['filing_date']} via SEC EDGAR",
            ticker=company["ticker"],
            company_name=company["name"],
            form=filing["form"],
            filing_date=filing["filing_date"],
            filing_url=filing["filing_url"],
            excerpt_labels=excerpt_labels,
            status_message=f"Fetched latest {filing['form']} for {company['ticker']} from SEC EDGAR",
            live_context=(
                "available" if market_context else "disabled" if not include_live_data else "unavailable"
            ),
        )

        return PreparedSource(
            document_text=excerpt_text,
            source=source,
            company_context=self._build_company_context(source, market_context),
            segments=segments,
            market_context=market_context,
        )

    async def prepare_image_source(
        self,
        *,
        files: list[tuple[str, str, bytes]],
    ) -> PreparedSource:
        if not files:
            raise ValueError("Upload at least one image")
        if len(files) > self.settings.max_image_count:
            raise ValueError(f"Upload at most {self.settings.max_image_count} images")

        assets: list[UploadedImageAsset] = []
        for index, (filename, mime_type, data) in enumerate(files, start=1):
            safe_name = filename or f"image-{index}"
            content_type = (mime_type or "").lower()
            if content_type not in SUPPORTED_IMAGE_MIME_TYPES:
                raise ValueError("Supported image types: PNG, JPEG")
            if len(data) > self.settings.max_image_bytes:
                raise ValueError(
                    f"Each image must be <= {self.settings.max_image_bytes // (1024 * 1024)}MB"
                )
            assets.append(
                UploadedImageAsset(
                    evidence_id=f"IMG-{index}",
                    filename=safe_name,
                    mime_type=content_type,
                    data=data,
                )
            )

        client = AsyncOpenAI(
            api_key=self.settings.cerebras_api_key,
            base_url=self.settings.cerebras_base_url,
        )
        segments = await asyncio.gather(
            *(self._index_image_asset(client, asset) for asset in assets)
        )
        document_text = self._join_segments(segments)
        if not document_text.strip():
            raise ValueError("No structured evidence extracted from uploaded images")

        source = AnalysisSourceMetadata(
            mode="image_bundle",
            title=f"{len(assets)} uploaded image exhibits",
            subtitle="Gemma vision indexed the uploaded exhibits before agent routing",
            pages=len(assets),
            excerpt_labels=[asset.filename for asset in assets[:4]],
            status_message=f"Indexed {len(assets)} uploaded images with Gemma 4 vision",
            live_context="not_applicable",
        )
        return PreparedSource(
            document_text=document_text,
            source=source,
            company_context=(
                "Uploaded exhibits were first converted into structured visual evidence with "
                "Gemma 4 image understanding, then routed to the specialist agents."
            ),
            segments=segments,
        )

    def _pdf_to_segments(self, pdf_bytes: bytes) -> tuple[list[SourceSegment], int]:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        segments: list[SourceSegment] = []
        for index, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                page_number = index + 1
                segments.append(
                    SourceSegment(
                        title=f"PAGE {page_number}",
                        text=text.strip(),
                        ordinal=len(segments),
                        provenance=EvidenceProvenance(
                            source_type="pdf",
                            label=f"Page {page_number}",
                            pages=[page_number],
                        ),
                    )
                )
        count = len(doc)
        doc.close()
        return segments, count

    def _sec_headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.settings.sec_user_agent,
            "Accept": "application/json, text/html;q=0.9, text/plain;q=0.8, */*;q=0.5",
        }

    def _clean_text(self, text: str) -> str:
        text = text.replace("\r", "\n").replace("\xa0", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _html_to_text(self, markup: str) -> str:
        text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", markup)
        text = re.sub(r"(?i)<br\s*/?>", "\n", text)
        text = re.sub(r"(?i)</(p|div|tr|li|h1|h2|h3|h4|h5|h6|table|section)>", "\n", text)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        return self._clean_text(html.unescape(text))

    def _prepare_filing_excerpt(self, document_text: str) -> tuple[list[SourceSegment], list[str]]:
        cleaned = self._clean_text(document_text)
        if len(cleaned) <= self.settings.max_filing_text_chars:
            return [
                SourceSegment(
                    title="Full Filing Text",
                    text=cleaned,
                    ordinal=0,
                    provenance=EvidenceProvenance(
                        source_type="sec_filing",
                        label="Full Filing Text",
                        section="Full Filing Text",
                        char_range=f"0-{len(cleaned)}",
                    ),
                )
            ], ["Full filing text"]

        segments: list[tuple[str, str]] = [("Opening Sections", cleaned[:14000])]
        for label, pattern in SECTION_HINTS + TERM_HINTS:
            match = re.search(pattern, cleaned, flags=re.IGNORECASE)
            if not match:
                continue
            start = max(0, match.start() - 1500)
            end = min(len(cleaned), match.end() + 7000)
            segments.append((label, cleaned[start:end]))
        segments.append(("Closing Sections", cleaned[-10000:]))

        routed_segments: list[SourceSegment] = []
        labels: list[str] = []
        seen_signatures: set[str] = set()
        total = 0

        for label, segment in segments:
            snippet = segment.strip()
            signature = snippet[:250]
            if not snippet or signature in seen_signatures:
                continue

            remaining = self.settings.max_filing_text_chars - total
            if remaining < 2000:
                break

            block_text = snippet[:remaining]
            start_index = cleaned.find(snippet[: min(len(snippet), 120)])
            end_index = start_index + len(block_text) if start_index >= 0 else None
            routed_segments.append(
                SourceSegment(
                    title=label,
                    text=block_text,
                    ordinal=len(routed_segments),
                    provenance=EvidenceProvenance(
                        source_type="sec_filing",
                        label=label,
                        section=label,
                        char_range=(
                            f"{start_index}-{end_index}" if start_index >= 0 and end_index is not None else None
                        ),
                    ),
                )
            )
            labels.append(label)
            seen_signatures.add(signature)
            total += len(block_text)

        return routed_segments, labels or ["Focused filing excerpts"]

    def _join_segments(self, segments: list[SourceSegment]) -> str:
        return "\n\n".join(
            f"--- {segment.title} ---\n{segment.text}"
            for segment in segments
            if segment.text.strip()
        )

    async def _index_image_asset(
        self,
        client: AsyncOpenAI,
        asset: UploadedImageAsset,
    ) -> SourceSegment:
        data_uri = (
            f"data:{asset.mime_type};base64,"
            f"{base64.b64encode(asset.data).decode('ascii')}"
        )

        response = await client.chat.completions.create(
            model=self.settings.model,
            temperature=0.1,
            max_tokens=1000,
            messages=[
                {"role": "system", "content": VISION_INDEX_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Evidence ID: {asset.evidence_id}\n"
                                f"Filename: {asset.filename}\n"
                                "Extract grounded due-diligence evidence from this image."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": data_uri},
                        },
                    ],
                },
            ],
        )

        raw = response.choices[0].message.content or ""
        payload = parse_json_object(raw) or {}
        title = str(payload.get("title") or asset.filename).strip() or asset.filename
        document_type = str(payload.get("document_type") or "unknown").strip() or "unknown"
        visible_text = str(payload.get("visible_text") or "").strip()
        observations = [
            str(item).strip()
            for item in (payload.get("observations") or [])
            if str(item).strip()
        ]
        signals = [
            str(item).strip()
            for item in (payload.get("signals") or [])
            if str(item).strip()
        ]

        if not visible_text and not observations and not signals:
            visible_text = raw.strip() or "Vision extraction returned no structured text."

        text_parts = [
            f"Image exhibit ID: {asset.evidence_id}",
            f"Filename: {asset.filename}",
            f"Document type: {document_type}",
        ]
        if signals:
            text_parts.append("Signals:\n- " + "\n- ".join(signals))
        if visible_text:
            text_parts.append("Visible text:\n" + visible_text)
        if observations:
            text_parts.append("Visual observations:\n- " + "\n- ".join(observations))

        return SourceSegment(
            title=f"{asset.evidence_id} | {title}",
            text="\n\n".join(text_parts).strip(),
            ordinal=max(int(asset.evidence_id.split("-")[-1]) - 1, 0),
            provenance=EvidenceProvenance(
                source_type="image",
                label=asset.filename,
                section=asset.evidence_id,
            ),
        )

    async def _get_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        **kwargs,
    ) -> dict:
        response = await client.get(url, **kwargs)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}

    async def _resolve_company_by_ticker(
        self,
        client: httpx.AsyncClient,
        ticker: str,
    ) -> dict:
        listing = await self._get_json(
            client,
            self.settings.sec_ticker_map_url,
            headers=self._sec_headers(),
        )
        upper_ticker = ticker.upper()
        for company in listing.values():
            if company.get("ticker", "").upper() == upper_ticker:
                cik = str(company["cik_str"]).zfill(10)
                return {
                    "ticker": upper_ticker,
                    "name": company["title"],
                    "cik": cik,
                    "cik_int": int(company["cik_str"]),
                }
        raise LookupError(f"Ticker {ticker.upper()} not found in SEC listing")

    async def _fetch_latest_filing(
        self,
        client: httpx.AsyncClient,
        company: dict,
        form: str,
    ) -> dict:
        submissions = await self._get_json(
            client,
            f"{self.settings.sec_submissions_url}/CIK{company['cik']}.json",
            headers=self._sec_headers(),
        )
        recent = submissions.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])

        for index, found_form in enumerate(forms):
            if str(found_form).upper() != form.upper():
                continue

            accession = recent["accessionNumber"][index]
            accession_nodashes = accession.replace("-", "")
            primary_doc = recent["primaryDocument"][index]
            return {
                "form": found_form,
                "filing_date": recent["filingDate"][index],
                "accession": accession,
                "primary_document": primary_doc,
                "filing_url": (
                    f"{self.settings.sec_archives_url}/"
                    f"{company['cik_int']}/{accession_nodashes}/{primary_doc}"
                ),
            }

        raise LookupError(f"No recent {form.upper()} filing found for {company['ticker']}")

    async def _fetch_filing_text(
        self,
        client: httpx.AsyncClient,
        filing: dict,
    ) -> str:
        response = await client.get(
            filing["filing_url"],
            headers=self._sec_headers(),
            follow_redirects=True,
        )
        response.raise_for_status()
        body = response.text
        return self._html_to_text(body) if "<html" in body.lower() else self._clean_text(body)

    async def _fetch_market_context(
        self,
        client: httpx.AsyncClient,
        ticker: str,
    ) -> MarketContext | None:
        if not self.settings.finnhub_api_key:
            return None

        params = {"symbol": ticker.upper(), "token": self.settings.finnhub_api_key}
        today = date.today()
        week_ago = today - timedelta(days=7)

        quote_task = client.get(f"{self.settings.finnhub_api_url}/quote", params=params)
        profile_task = client.get(f"{self.settings.finnhub_api_url}/stock/profile2", params=params)
        news_task = client.get(
            f"{self.settings.finnhub_api_url}/company-news",
            params={**params, "from": week_ago.isoformat(), "to": today.isoformat()},
        )
        quote_resp, profile_resp, news_resp = await asyncio.gather(
            quote_task, profile_task, news_task
        )

        quote_resp.raise_for_status()
        profile_resp.raise_for_status()
        news_resp.raise_for_status()

        quote = quote_resp.json()
        profile = profile_resp.json()
        news_items = news_resp.json()[:3]

        return MarketContext(
            provider="Finnhub",
            quote=MarketQuote(
                current=quote.get("c"),
                change=quote.get("d"),
                percent_change=quote.get("dp"),
                high=quote.get("h"),
                low=quote.get("l"),
                open=quote.get("o"),
                previous_close=quote.get("pc"),
            ),
            profile=MarketProfile(
                name=profile.get("name"),
                exchange=profile.get("exchange"),
                industry=profile.get("finnhubIndustry"),
                market_cap_m=profile.get("marketCapitalization"),
                country=profile.get("country"),
                weburl=profile.get("weburl"),
            ),
            news=[
                MarketHeadline(
                    headline=item.get("headline", ""),
                    source=item.get("source", ""),
                    url=item.get("url", ""),
                    summary=item.get("summary", ""),
                    datetime=item.get("datetime"),
                )
                for item in news_items
            ],
        )

    def _build_company_context(
        self,
        source: AnalysisSourceMetadata,
        market_context: MarketContext | None,
    ) -> str:
        lines = [
            f"Source type: {source.mode}",
            f"Source label: {source.title}",
            f"Source detail: {source.subtitle}",
        ]
        if source.filing_url:
            lines.append(f"SEC filing URL: {source.filing_url}")
        if source.excerpt_labels:
            lines.append(f"Excerpt sections included: {', '.join(source.excerpt_labels)}")

        if market_context:
            quote = market_context.quote
            profile = market_context.profile
            if quote.current is not None:
                lines.append(
                    f"Market snapshot: current price {quote.current}, daily change "
                    f"{quote.change}, {quote.percent_change} percent"
                )
            if profile.industry:
                lines.append(f"Industry: {profile.industry}")
            if profile.market_cap_m is not None:
                lines.append(f"Market cap: approximately {profile.market_cap_m} million")
            for index, item in enumerate(market_context.news, start=1):
                if item.headline:
                    lines.append(f"Recent headline {index}: {item.headline}")
        else:
            lines.append("No live market context provided.")

        return "\n".join(lines)
