"""Reproducible evaluation metrics (Module 7).

All metrics are computed from actual extraction/verification results — no
fabricated performance numbers. Compares baseline extraction vs evidence-verified
extraction against a manually annotated ground-truth dataset.
"""

from typing import Dict, List, Optional

from app.core.logging import logger
from app.schemas.common import VerificationStatus


def _match(pred: Optional[str], truth: Optional[str]) -> bool:
    if truth is None or truth == "":
        return pred is None or pred == ""
    if pred is None:
        return False
    return str(pred).strip().lower() == str(truth).strip().lower()


def _num(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(str(val).strip())
    except (ValueError, TypeError):
        return None


def _num_match(pred: Optional[str], truth: Optional[str], tol: float = 0.01) -> bool:
    p, t = _num(pred), _num(truth)
    if p is None or t is None:
        return _match(pred, truth)
    return abs(p - t) <= tol


class EvaluationMetrics:
    """Computes field-level and retrieval metrics from actual results."""

    def __init__(self, numeric_tolerance: float = 0.01):
        self.numeric_tolerance = numeric_tolerance

    def field_metrics(
        self,
        ground_truth: Dict[str, Optional[str]],
        predictions: Dict[str, Optional[str]],
        fields: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Precision, recall, F1, and accuracy over invoice fields."""
        fields = fields or list(ground_truth.keys())
        tp = fp = fn = tn = 0
        correct = 0
        total = 0
        per_field: Dict[str, Dict[str, float]] = {}

        for field in fields:
            truth = ground_truth.get(field)
            pred = predictions.get(field)
            base_field = field.rsplit(":", 1)[-1]
            matched = _num_match(pred, truth, self.numeric_tolerance) if base_field in (
                "subtotal", "tax_amount", "total_amount"
            ) else _match(pred, truth)
            total += 1
            if matched:
                correct += 1
                tp += 1
            else:
                if truth is None or truth == "":
                    if pred is not None and pred != "":
                        fp += 1
                    else:
                        tn += 1
                else:
                    fn += 1
            per_field[field] = {"correct": 1.0 if matched else 0.0}

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        accuracy = correct / total if total else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "fields_evaluated": total,
            "fields_correct": correct,
            "per_field": per_field,
        }
    def verification_metrics(
        self,
        results: List[Dict],
    ) -> Dict[str, float]:
        """Evidence verification accuracy and unsupported extraction rate.

        Each result item: {field, extracted_value, status, ground_truth}.
        """
        total = len(results)
        if total == 0:
            return {"verification_accuracy": 0.0, "unsupported_extraction_rate": 0.0}

        verified_count = sum(1 for r in results if r["status"] == VerificationStatus.VERIFIED)
        correct_verified = sum(
            1 for r in results
            if r["status"] == VerificationStatus.VERIFIED
            and _match(r["extracted_value"], r.get("ground_truth"))
        )
        unsupported = sum(
            1 for r in results
            if r["extracted_value"] not in (None, "")
            and r["status"]
            in (VerificationStatus.MISSING, VerificationStatus.CONFLICTING)
        )
        extracted_any = sum(1 for r in results if r["extracted_value"] not in (None, ""))

        return {
            "verification_accuracy": round(correct_verified / total, 4),
            "verified_rate": round(verified_count / total, 4),
            "unsupported_extraction_rate": round(unsupported / extracted_any, 4) if extracted_any else 0.0,
            "extracted_fields": extracted_any,
            "total_fields": total,
        }

    def retrieval_metrics(
        self,
        queries: List[Dict],
    ) -> Dict[str, float]:
        """Retrieval precision@k and recall@k.

        Each query item: {retrieved_chunk_ids: [..], relevant_chunk_ids: [..], k: int}.
        """
        precisions = []
        recalls = []
        for q in queries:
            k = q.get("k", 5)
            retrieved = q.get("retrieved_chunk_ids", [])[:k]
            relevant = set(q.get("relevant_chunk_ids", []))
            if not relevant:
                continue
            retrieved_set = set(retrieved)
            hit = len(retrieved_set & relevant)
            precisions.append(hit / len(retrieved) if retrieved else 0.0)
            recalls.append(hit / len(relevant))
        return {
            "retrieval_precision_at_k": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
            "retrieval_recall_at_k": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
            "queries_evaluated": len(precisions),
        }

    def compare_baseline_vs_verified(
        self,
        baseline: Dict[str, Optional[str]],
        verified: Dict[str, Optional[str]],
        ground_truth: Dict[str, Optional[str]],
        verification_results: List[Dict],
    ) -> Dict:
        """Compare extraction before vs after evidence validation."""
        baseline_metrics = self.field_metrics(ground_truth, baseline)
        verified_metrics = self.field_metrics(ground_truth, verified)
        verif_metrics = self.verification_metrics(verification_results)
        return {
            "baseline": baseline_metrics,
            "after_verification": verified_metrics,
            "verification": verif_metrics,
            "improvement": {
                "accuracy": round(verified_metrics["accuracy"] - baseline_metrics["accuracy"], 4),
                "f1": round(verified_metrics["f1"] - baseline_metrics["f1"], 4),
            },
        }

