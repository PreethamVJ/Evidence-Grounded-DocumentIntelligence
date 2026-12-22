"""Tests for Module 5 (structured invoice extraction)."""

from app.extraction.invoice import InvoiceExtractor
from app.extraction.llm import RuleBasedLLM


def test_rule_based_extracts_all_fields():
    text = (
        "Acme Supplies Inc.\n"
        "Vendor: Acme Supplies Inc.\n"
        "Invoice #: INV-2024-001\n"
        "Invoice Date: 2024-01-15\n"
        "Due Date: 2024-02-15\n"
        "Payment Terms: Net 30\n"
        "Subtotal: 1000.00\n"
        "Tax: 100.00\n"
        "Total: 1100.00\n"
    )
    result = RuleBasedLLM().extract_invoice(text)
    assert result.invoice_number == "INV-2024-001"
    assert result.vendor_name == "Acme Supplies Inc."
    assert result.invoice_date == "2024-01-15"
    assert result.due_date == "2024-02-15"
    assert result.subtotal == 1000.0
    assert result.tax_amount == 100.0
    assert result.total_amount == 1100.0
    assert result.payment_terms == "Net 30"


def test_rule_based_returns_null_for_missing():
    text = "Just some random text with no invoice fields at all."
    result = RuleBasedLLM().extract_invoice(text)
    assert result.invoice_number is None
    assert result.vendor_name is None
    assert result.invoice_date is None
    assert result.due_date is None
    assert result.subtotal is None
    assert result.tax_amount is None
    assert result.total_amount is None
    assert result.payment_terms is None


def test_extractor_uses_llm_provider():
    extractor = InvoiceExtractor(retriever=None, llm_provider=RuleBasedLLM())
    text = "Invoice #: INV-999. Vendor: X Corp. Total: 50.00."
    result = extractor.extract("doc-x", text)
    assert result.invoice_number == "INV-999"
