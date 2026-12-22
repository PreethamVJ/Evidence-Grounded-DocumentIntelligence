"""Spreadsheet extraction using Pandas + OpenPyXL/XLRD, preserving sheet metadata."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd

from app.core.logging import logger


@dataclass
class ExcelSheet:
    """A single spreadsheet sheet with extracted data and source metadata."""

    sheet_name: str
    text: str            # tabular text representation (headers + rows)
    source_ref: str      # e.g. "Sheet1"
    row_count: int = 0
    col_count: int = 0


@dataclass
class ExcelExtraction:
    document_id: str
    filename: str
    sheets: List[ExcelSheet] = field(default_factory=list)

    @property
    def sheet_count(self) -> int:
        return len(self.sheets)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sheets if s.text.strip())


def _dataframe_to_text(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a clean, header-preserving text block."""
    if df.empty:
        return ""
    # Use a readable markdown-ish table; headers preserved on every chunk later.
    lines = []
    header = " | ".join(str(c) for c in df.columns)
    lines.append(header)
    lines.append("-" * len(header))
    for _, row in df.iterrows():
        lines.append(" | ".join("" if pd.isna(v) else str(v) for v in row.tolist()))
    return "\n".join(lines)


def extract_excel(document_id: str, file_path: Path, filename: str) -> ExcelExtraction:
    """Extract all sheets from an Excel file (xlsx/xls), preserving sheet names.

    Handles malformed/empty documents gracefully.
    """
    extraction = ExcelExtraction(document_id=document_id, filename=filename)

    try:
        excel_file = pd.ExcelFile(str(file_path))
    except Exception as exc:
        logger.error("Failed to open Excel %s: %s", filename, exc)
        return extraction

    for sheet_name in excel_file.sheet_names:
        try:
            df = pd.read_excel(excel_file, sheet_name=sheet_name, header=0)
        except Exception as exc:  # pragma: no cover - per-sheet failure
            logger.warning("Failed to read sheet %s of %s: %s", sheet_name, filename, exc)
            df = pd.DataFrame()

        # Drop fully-empty rows/columns but keep structure
        df = df.dropna(how="all").dropna(axis=1, how="all")
        text = _dataframe_to_text(df)

        extraction.sheets.append(
            ExcelSheet(
                sheet_name=sheet_name,
                text=text,
                source_ref=sheet_name,
                row_count=len(df),
                col_count=len(df.columns),
            )
        )

    excel_file.close()
    logger.info(
        "Extracted Excel %s: %d sheets, %d total chars",
        filename,
        extraction.sheet_count,
        len(extraction.full_text),
    )
    return extraction
