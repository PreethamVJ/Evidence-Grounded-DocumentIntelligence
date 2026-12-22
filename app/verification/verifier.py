"""Evidence-grounded field verification (Module 6).

For every extracted field the verifier retrieves supporting chunks, compares the
extracted value against the source text, and assigns a status:

    verified          - value is present in the supporting evidence
    unverified        - evidence exists but does not confirm the value
    conflicting_evidence - evidence mentions the field with a different value
    missing_evidence  - no relevant evidence could be retrieved
"""

import uuid
from typing import Any, Dict, List, Optional

from app.core.config import TOP_K
from app.core.logging import logger
from app.retrieval.retriever import Retriever
from app.schemas.common import (
    ExtractedField,
    InvoiceExtraction,
    VerificationResult,
    VerificationStatus,
)


class FieldVerifier:
    def __init__(self, retriever: Retriever, top_k: int = TOP_K):
        self.retriever = retriever
        self.top_k = top_k

    def verify_document(self, document_id: str, extraction: InvoiceExtraction) -> VerificationResult:
        verifications: List[ExtractedField] = []
        for field_name, value in extraction.to_field_list():
            vf = self._verify_field(document_id, field_name, value)
            verifications.append(vf)

        verified = sum(1 for v in verifications if v.status == VerificationStatus.VERIFIED)
        total = len(verifications)
        summary = {
            "total_fields": total,
            "verified": verified,
            "unverified": sum(1 for v in verifications if v.status == VerificationStatus.UNVERIFIED),
            "conflicting": sum(1 for v in verifications if v.status == VerificationStatus.CONFLICTING),
            "missing_evidence": sum(1 for v in verifications if v.status == VerificationStatus.MISSING),
            "verification_rate": round(verified / total, 3) if total else 0.0,
        }
        return VerificationResult(
            document_id=uuid.UUID(document_id) if isinstance(document_id, str) else document_id,
            field_verifications=verifications,
            summary=summary,
        )

    def _verify_field(
        self, document_id: str, field_name: str, value: Any
    ) -> ExtractedField:
        if value is None:
            return ExtractedField(
                field_name=field_name,
                value=None,
                status=VerificationStatus.MISSING,
                evidence=None,
                source_ref=None,
            )

        # Retrieve evidence relevant to this field + its extracted value
        query = f"{field_name} {value}"
        hits = self.retriever.retrieve(query, document_id=document_id, top_k=self.top_k)

        if not hits:
            return ExtractedField(
                field_name=field_name,
                value=value,
                status=VerificationStatus.MISSING,
                evidence=None,
                source_ref=None,
            )

        value_str = str(value)
        best_evidence = hits[0]
        best_text = best_evidence.get("text", "")
        source_ref = best_evidence.get("source_ref") or "unknown"

        # Determine status
        value_in_evidence = value_str.lower() in best_text.lower()
        field_mentioned = field_name.replace("_", " ").lower() in best_text.lower()

        # Detect a conflicting different value in evidence (currency-like token)
        import re

        currency_tokens = re.findall(r"[\$€£₹]\s*\d[\d,\.]*(?:\.\d{2})?", best_text)
        different_value = any(
            tok.replace(" ", "") != value_str.replace(" ", "") for tok in currency_tokens
        ) if currency_tokens else False

        if value_in_evidence:
            status = VerificationStatus.VERIFIED
        elif field_mentioned and different_value:
            status = VerificationStatus.CONFLICTING
        elif field_mentioned:
            status = VerificationStatus.UNVERIFIED
        else:
            status = VerificationStatus.MISSING

        evidence_snippet = best_text[:300]
        return ExtractedField(
            field_name=field_name,
            value=value,
            status=status,
            evidence=evidence_snippet,
            source_ref=source_ref,
        )
