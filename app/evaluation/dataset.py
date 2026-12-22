"""Manually annotated ground-truth dataset and test-document generator (Module 7).

Defines expected invoice field values for synthetic test documents and provides
helpers to generate PDF/XLSX test fixtures used by the evaluation suite.
"""

import json
from pathlib import Path
from typing import Dict, List

from app.core.config import EVALUATION_DIR, UPLOADS_DIR
from app.core.logging import logger

# Manually annotated ground truth: filename -> expected invoice fields
GROUND_TRUTH: Dict[str, Dict[str, str]] = {
    "invoice_alpha.pdf": {
        "invoice_number": "INV-2024-001",
        "vendor_name": "Acme Supplies Inc.",
        "invoice_date": "2024-01-15",
        "due_date": "2024-02-15",
        "subtotal": "1000.00",
        "tax_amount": "100.00",
        "total_amount": "1100.00",
        "payment_terms": "Net 30",
    },
    "invoice_beta.xlsx": {
        "invoice_number": "INV-2024-002",
        "vendor_name": "Global Traders Ltd",
        "invoice_date": "2024-03-10",
        "due_date": "2024-04-10",
        "subtotal": "2500.00",
        "tax_amount": "250.00",
        "total_amount": "2750.00",
        "payment_terms": "Net 15",
    },
    "invoice_gamma.pdf": {
        # Document with a missing due date and conflicting-style layout
        "invoice_number": "INV-2024-003",
        "vendor_name": "Tech Components Co",
        "invoice_date": "2024-05-01",
        "due_date": "",
        "subtotal": "500.00",
        "tax_amount": "50.00",
        "total_amount": "550.00",
        "payment_terms": "Due on receipt",
    },
}

GROUND_TRUTH_PATH = EVALUATION_DIR / "ground_truth.json"


def save_ground_truth() -> Path:
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH_PATH.write_text(json.dumps(GROUND_TRUTH, indent=2))
    logger.info("Saved ground truth to %s (%d documents)", GROUND_TRUTH_PATH, len(GROUND_TRUTH))
    return GROUND_TRUTH_PATH


def load_ground_truth() -> Dict[str, Dict[str, str]]:
    if GROUND_TRUTH_PATH.exists():
        return json.loads(GROUND_TRUTH_PATH.read_text())
    return GROUND_TRUTH


def expected_for(filename: str) -> Dict[str, str]:
    return GROUND_TRUTH.get(filename, {})


# ---------------------------------------------------------------------------
# Test document generation
# ---------------------------------------------------------------------------

def _alpha_pdf_text() -> str:
    return (
        "Acme Supplies Inc.\n"
        "123 Industrial Way, Springfield\n"
        "Invoice #: INV-2024-001\n"
        "Invoice Date: 2024-01-15\n"
        "Due Date: 2024-02-15\n"
        "Payment Terms: Net 30\n"
        "\n"
        "Description          Quantity  Unit Price  Amount\n"
        "Widget A               10       100.00   1000.00\n"
        "\n"
        "Subtotal: 1000.00\n"
        "Tax (10%): 100.00\n"
        "Total: 1100.00\n"
    )


def _gamma_pdf_text() -> str:
    return (
        "Tech Components Co\n"
        "456 Tech Park Drive\n"
        "Invoice Number: INV-2024-003\n"
        "Date: 2024-05-01\n"
        "Payment Terms: Due on receipt\n"
        "\n"
        "Item                 Amount\n"
        "Resistor Kit            500.00\n"
        "\n"
        "Subtotal: 500.00\n"
        "Tax: 50.00\n"
        "Total: 550.00\n"
    )


def generate_test_documents(output_dir: Path = UPLOADS_DIR) -> List[Path]:
    """Generate synthetic PDF/XLSX test invoices and return their paths."""
    import fitz  # PyMuPDF
    from openpyxl import Workbook  # type: ignore

    output_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    # invoice_alpha.pdf
    pdf_path = output_dir / "invoice_alpha.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), _alpha_pdf_text(), fontsize=10)
    doc.save(str(pdf_path))
    doc.close()
    created.append(pdf_path)

    # invoice_gamma.pdf (missing due date)
    pdf_path = output_dir / "invoice_gamma.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), _gamma_pdf_text(), fontsize=10)
    doc.save(str(pdf_path))
    doc.close()
    created.append(pdf_path)

    # invoice_beta.xlsx
    xlsx_path = output_dir / "invoice_beta.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Invoice"
    data = [
        ["Global Traders Ltd", "", ""],
        ["Invoice #:", "INV-2024-002", ""],
        ["Invoice Date:", "2024-03-10", ""],
        ["Due Date:", "2024-04-10", ""],
        ["Payment Terms:", "Net 15", ""],
        ["", "", ""],
        ["Description", "Quantity", "Amount"],
        ["Gadget B", 25, 100.00],
        ["", "", ""],
        ["Subtotal", "", 2500.00],
        ["Tax (10%)", "", 250.00],
        ["Total", "", 2750.00],
    ]
    for row in data:
        ws.append(row)
    wb.save(str(xlsx_path))
    created.append(xlsx_path)

    logger.info("Generated %d test documents in %s", len(created), output_dir)
    return created
