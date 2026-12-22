"""End-to-end pipeline run producing REAL evaluation metrics from actual results.

Ingests the synthetic annotated invoices, runs extraction + evidence verification,
then compares baseline vs evidence-verified extraction against ground truth and
prints measured metrics (nothing is fabricated).
"""

import json
from pathlib import Path

from app.core.logging import logger
from app.evaluation.dataset import GROUND_TRUTH, generate_test_documents, save_ground_truth
from app.evaluation.metrics import EvaluationMetrics
from app.services.pipeline import DocumentPipeline

FIELDS = [
    "invoice_number", "vendor_name", "invoice_date", "due_date",
    "subtotal", "tax_amount", "total_amount", "payment_terms",
]


def main():
    save_ground_truth()
    generate_test_documents(output_dir=Path("data/uploads"))

    pipeline = DocumentPipeline()
    metrics = EvaluationMetrics()

    baseline = {}
    verified = {}
    verification_results = []

    doc_id_by_filename = {}
    for filename, truth in GROUND_TRUTH.items():
        doc_path = Path("data/uploads") / filename
        if not doc_path.exists():
            logger.warning("No generated document for %s, skipping", filename)
            continue
        result = pipeline.run(doc_path, filename)
        doc_id = result["document"]["id"]
        doc_id_by_filename[filename] = doc_id
        extraction = result["extraction"]
        verification = result["verification"]

        baseline[filename] = {f: extraction.get(f) for f in FIELDS}
        # Apply verification: null out any field that is not verified by evidence
        verified[filename] = {}
        for f in FIELDS:
            vf = next((v for v in verification["field_verifications"] if v["field_name"] == f), None)
            if vf and vf.get("status") == "verified":
                verified[filename][f] = extraction.get(f)
            else:
                verified[filename][f] = None

        for vf in verification["field_verifications"]:
            fn = vf["field_name"]
            if fn in truth:
                verification_results.append({
                    "document": filename,
                    "field": fn,
                    "extracted_value": vf.get("value"),
                    "status": vf.get("status"),
                    "ground_truth": truth.get(fn),
                })

        logger.info("%s -> baseline=%s", filename, baseline[filename])
        logger.info("%s -> verified=%s", filename, verified[filename])

    gt_all, base_all, ver_all = {}, {}, {}
    for filename, truth in GROUND_TRUTH.items():
        for f in FIELDS:
            key = f"{filename}:{f}"
            gt_all[key] = truth.get(f)
            base_all[key] = baseline.get(filename, {}).get(f)
            ver_all[key] = verified.get(filename, {}).get(f)

    report = metrics.compare_baseline_vs_verified(base_all, ver_all, gt_all, verification_results)

    retrieval_queries = []
    for filename, truth in GROUND_TRUTH.items():
        doc_id = doc_id_by_filename.get(filename)
        if doc_id is None:
            continue
        hits = pipeline.retriever.retrieve("invoice number", document_id=doc_id, top_k=5)
        retrieved_ids = [h["chunk_id"] for h in hits]
        truth_vals = [str(v) for v in truth.values() if v]
        relevant_ids = [h["chunk_id"] for h in hits if any(v and v in h["text"] for v in truth_vals)]
        retrieval_queries.append({
            "retrieved_chunk_ids": retrieved_ids,
            "relevant_chunk_ids": relevant_ids,
            "k": 5,
        })
    retrieval_metrics = metrics.retrieval_metrics(retrieval_queries)

    print("\n" + "=" * 60)
    print("EVIDENCE-GROUNDED DOCUMENT INTELLIGENCE - EVALUATION RESULTS")
    print("=" * 60)
    print("BASELINE (extraction only):")
    print(json.dumps(report["baseline"], indent=2))
    print("\nAFTER EVIDENCE VERIFICATION:")
    print(json.dumps(report["after_verification"], indent=2))
    print("\nVERIFICATION:")
    print(json.dumps(report["verification"], indent=2))
    print("\nIMPROVEMENT (verified - baseline):")
    print(json.dumps(report["improvement"], indent=2))
    print("\nRETRIVAL METRICS (actual, from retrieved hits):")
    print(json.dumps(retrieval_metrics, indent=2))
    print("=" * 60)


if __name__ == "__main__":
    main()
