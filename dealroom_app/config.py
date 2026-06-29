from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True, slots=True)
class Settings:
    app_name: str
    app_title: str
    model: str
    cerebras_api_key: str
    cerebras_base_url: str
    finnhub_api_key: str
    sec_user_agent: str
    frontend_path: Path
    max_pdf_bytes: int
    max_image_bytes: int
    max_image_count: int
    max_filing_text_chars: int
    sec_ticker_map_url: str
    sec_submissions_url: str
    sec_archives_url: str
    finnhub_api_url: str

    @classmethod
    def from_env(cls) -> "Settings":
        api_key = os.getenv("CEREBRAS_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("CEREBRAS_API_KEY must be set")

        return cls(
            app_name="dealroom",
            app_title="DealRoom",
            model="gemma-4-31b",
            cerebras_api_key=api_key,
            cerebras_base_url="https://api.cerebras.ai/v1",
            finnhub_api_key=os.getenv("FINNHUB_API_KEY", "").strip(),
            sec_user_agent=os.getenv(
                "SEC_USER_AGENT",
                "DealRoom demo team contact@dealroom.local",
            ),
            frontend_path=BASE_DIR / "index.html",
            max_pdf_bytes=50 * 1024 * 1024,
            max_image_bytes=8 * 1024 * 1024,
            max_image_count=6,
            max_filing_text_chars=80000,
            sec_ticker_map_url="https://www.sec.gov/files/company_tickers.json",
            sec_submissions_url="https://data.sec.gov/submissions",
            sec_archives_url="https://www.sec.gov/Archives/edgar/data",
            finnhub_api_url="https://finnhub.io/api/v1",
        )


settings = Settings.from_env()
