from __future__ import annotations

import re

import httpx
from openai import APIError, APIStatusError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from .analysis_service import AnalysisService
from .config import settings
from .evidence_routing import EvidenceRoutingService
from .schemas import FollowUpRequest, PublicCompanyRequest
from .source_ingestion import SourcePreparationService

app = FastAPI(title=settings.app_title)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

analysis_service = AnalysisService(settings, EvidenceRoutingService())
source_service = SourcePreparationService(settings)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": settings.model,
        "framework": "google-adk",
        "finnhub_configured": bool(settings.finnhub_api_key),
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    pdf_bytes = await file.read()
    try:
        prepared_source = source_service.prepare_pdf_source(
            filename=file.filename or "uploaded.pdf",
            pdf_bytes=pdf_bytes,
        )
    except ValueError as exc:
        detail = str(exc)
        status_code = 400 if "Only PDF" in detail or "File too large" in detail else 422
        raise HTTPException(status_code=status_code, detail=detail) from exc

    return StreamingResponse(
        analysis_service.stream_analysis(prepared_source),
        media_type="text/event-stream",
    )


@app.post("/analyze/images")
async def analyze_images(files: list[UploadFile] = File(...)):
    try:
        prepared_source = await source_service.prepare_image_source(
            files=[
                (
                    upload.filename or "uploaded-image",
                    upload.content_type or "",
                    await upload.read(),
                )
                for upload in files
            ]
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except APIStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Vision indexing failed with status {exc.status_code}",
        ) from exc
    except APIError as exc:
        raise HTTPException(status_code=502, detail=f"Vision indexing failed: {exc}") from exc

    return StreamingResponse(
        analysis_service.stream_analysis(prepared_source),
        media_type="text/event-stream",
    )


@app.post("/analyze/company")
async def analyze_company(request: PublicCompanyRequest):
    ticker = request.ticker.strip().upper()
    form = request.form.strip().upper()

    if not re.fullmatch(r"[A-Z.\-]{1,10}", ticker):
        raise HTTPException(status_code=400, detail="Ticker must be 1-10 letters, dots, or hyphens")
    if form not in {"10-K", "10-Q", "8-K"}:
        raise HTTPException(status_code=400, detail="Supported forms: 10-K, 10-Q, 8-K")

    try:
        prepared_source = await source_service.prepare_public_company_source(
            ticker=ticker,
            form=form,
            include_live_data=request.include_live_data,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream filing fetch failed with status {exc.response.status_code}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream filing fetch failed: {exc}") from exc

    return StreamingResponse(
        analysis_service.stream_analysis(prepared_source),
        media_type="text/event-stream",
    )


@app.post("/followup")
async def followup(request: FollowUpRequest):
    return await analysis_service.answer_followup(request)


@app.get("/")
async def root():
    return FileResponse(settings.frontend_path)
