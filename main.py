"""Application entrypoint for DealRoom."""

from __future__ import annotations

from dealroom_app.api import app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
