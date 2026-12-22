"""FastAPI application entry point."""

from fastapi import FastAPI

from app.api.routes import documents
from app.core.config import get_settings
from app.core.logging import logger

app = FastAPI(
    title="Evidence-Grounded Document Intelligence",
    description=(
        "Extracts structured information from PDF and Excel documents and "
        "validates every extracted field against supporting source evidence."
    ),
    version="1.0.0",
)

app.include_router(documents.router, prefix="")

logger.info("Application configured: %s", get_settings())

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
