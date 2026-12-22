"""Tests for Module 7 (evaluation metrics)."""

from app.evaluation.metrics import EvaluationMetrics


def test_field_metrics_from_actual_results():
    gt = {
        "invoice_number": "INV-001",
        "vendor_name": "Acme",
        "invoice_date": "2024-01-01",
        "total_amount": "1100.00",
        "tax_amount": "",
    }
    pred = {
        "invoice_number": "INV-001",
        "vendor_name": "Acme",
        "invoice_date": "2024-01-02",  # wrong
        "total_amount": "1100.00",
        "tax_amount": "5.00",  # truth absent -> false positive
    }
    m = EvaluationMetrics().field_metrics(gt, pred)
    assert 0 <= m["precision"] <= 1
    assert 0 <= m["recall"] <= 1
    assert 0 <= m["f1"] <= 1
    assert 0 <= m["accuracy"] <= 1
    assert m["fields_evaluated"] == 5


def test_field_metrics_perfect_score():
    gt = {"invoice_number": "INV-001", "total_amount": "100.00"}
    pred = {"invoice_number": "INV-001", "total_amount": "100.00"}
    m = EvaluationMetrics().field_metrics(gt, pred)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["accuracy"] == 1.0


def test_verification_metrics():
    results = [
        {"field": "total", "extracted_value": "1100.00", "status": "verified", "ground_truth": "1100.00"},
        {"field": "tax", "extracted_value": "100.00", "status": "verified", "ground_truth": "100.00"},
        {"field": "date", "extracted_value": "2024-01-01", "status": "missing_evidence", "ground_truth": "2024-01-01"},
        {"field": "vendor", "extracted_value": "Acme", "status": "conflicting_evidence", "ground_truth": "Other"},
    ]
    m = EvaluationMetrics().verification_metrics(results)
    assert 0 <= m["verification_accuracy"] <= 1
    assert 0 <= m["unsupported_extraction_rate"] <= 1
    assert m["extracted_fields"] == 4


def test_retrieval_metrics():
    queries = [
        {"retrieved_chunk_ids": ["a", "b", "c"], "relevant_chunk_ids": ["a", "c"], "k": 3},
        {"retrieved_chunk_ids": ["x", "y"], "relevant_chunk_ids": ["x", "z"], "k": 2},
    ]
    m = EvaluationMetrics().retrieval_metrics(queries)
    assert 0 <= m["retrieval_precision_at_k"] <= 1
    assert 0 <= m["retrieval_recall_at_k"] <= 1
    assert m["queries_evaluated"] == 2


def test_compare_baseline_vs_verified():
    gt = {"invoice_number": "INV-001", "total_amount": "100.00"}
    baseline = {"invoice_number": "INV-001", "total_amount": "999.00"}
    verified = {"invoice_number": "INV-001", "total_amount": "100.00"}
    vres = [
        {"field": "invoice_number", "extracted_value": "INV-001", "status": "verified", "ground_truth": "INV-001"},
        {"field": "total_amount", "extracted_value": "100.00", "status": "verified", "ground_truth": "100.00"},
    ]
    report = EvaluationMetrics().compare_baseline_vs_verified(baseline, verified, gt, vres)
    assert "baseline" in report and "after_verification" in report
    assert "verification" in report
    assert "improvement" in report
