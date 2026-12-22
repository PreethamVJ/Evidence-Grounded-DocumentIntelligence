"""Pluggable LLM providers.

An Ollama client is provided for when a local Ollama server is running, and a
deterministic rule-based provider serves as an offline fallback so the pipeline
remains fully functional without any external LLM or model download.
"""

from abc import ABC, abstractmethod
from typing import Optional

from app.core.config import OLLAMA_BASE_URL, OLLAMA_MODEL, USE_OLLAMA
from app.core.logging import logger
from app.schemas.common import InvoiceExtraction


class LLMProvider(ABC):
    @abstractmethod
    def extract_invoice(self, context: str) -> InvoiceExtraction:
        """Extract invoice fields from the provided document context."""
        raise NotImplementedError


class OllamaLLM(LLMProvider):
    """Client for a local Ollama server using structured (Pydantic) output."""

    def __init__(self, model: str = OLLAMA_MODEL, base_url: str = OLLAMA_BASE_URL):
        self.model = model
        self.base_url = base_url
        self._client = None
        self._available = False

    def _ensure_client(self):
        if self._client is not None:
            return
        try:
            import ollama  # type: ignore

            self._client = ollama.Client(host=self.base_url)
            self._client.list()
            self._available = True
            logger.info("Ollama client connected at %s (model=%s)", self.base_url, self.model)
        except Exception as exc:
            logger.warning("Ollama unavailable (%s); falling back to rule-based extractor", exc)
            self._client = None
            self._available = False

    def extract_invoice(self, context: str) -> InvoiceExtraction:
        self._ensure_client()
        if not self._available or self._client is None:
            return _rule_based_extract(context)
        try:
            system_prompt = (
                "You are a careful document extraction assistant. Extract the following "
                "invoice fields from the provided text ONLY if they are explicitly present. "
                "If a field is not present, return null for it. Never invent or guess values. "
                "Fields: invoice_number, vendor_name, invoice_date, due_date, subtotal, "
                "tax_amount, total_amount, payment_terms. Return a JSON object with these keys."
            )
            response = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": context},
                ],
                format=InvoiceExtraction.model_json_schema(),
            )
            content = response.get("message", {}).get("content", "{}")
            return InvoiceExtraction.model_validate_json(content)
        except Exception as exc:  # pragma: no cover - runtime LLM failure
            logger.warning("Ollama extraction failed (%s); falling back to rule-based", exc)
            return _rule_based_extract(context)


class RuleBasedLLM(LLMProvider):
    """Offline, deterministic invoice extractor using regex + keyword heuristics.

    Never fabricates: a field is null unless a clear match is found in the text.
    """

    def extract_invoice(self, context: str) -> InvoiceExtraction:
        return _rule_based_extract(context)


def get_llm_provider() -> LLMProvider:
    """Return an Ollama provider when configured/available, else the rule-based fallback."""
    if USE_OLLAMA:
        return OllamaLLM()
    return RuleBasedLLM()
import re  # noqa: E402

_CURRENCY_RE = re.compile(r"[\$€£₹]\s*\d[\d,\.]*(?:\.\d{2})?|\d[\d,\.]*\s*\d{2}\b")
_DATE_RE = re.compile(
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b"
    r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b",
    re.IGNORECASE,
)

# Labels that mark the start of the *next* invoice field; used to stop a
# captured value from bleeding into subsequent fields after whitespace flattening.
_STOP_LABELS = [
    r"invoice\s*(?:#|no|number|num)",
    r"inv\s*(?:#|no)",
    r"vendor",
    r"bill\s*from",
    r"invoice\s*date",
    r"date\s*of\s*issue",
    r"dated",
    r"due\s*date",
    r"payment\s*due",
    r"payment\s*terms",
    r"\bterms\b",
    r"subtotal",
    r"\btax\b",
    r"vat",
    r"gst",
    r"total\s*(?:amount)?",
    r"balance\s*due",
    r"amount\s*due",
    r"grand\s*total",
    r"description",
    r"quantity",
    r"unit\s*price",
    r"\bamount\b",
    r"\bitem\b",
]


def _first_line_vendor(context: str) -> Optional[str]:
    """Heuristic: the vendor is often the first non-empty line of the document."""
    for line in context.splitlines():
        line = line.strip()
        if not line:
            continue
        # Skip lines that look like field labels
        if re.search(r"(invoice|bill|date|total|tax|subtotal|terms|vendor|from)\b", line, re.IGNORECASE):
            continue
        # Take the first token-segment before a table separator
        segment = line.split("|")[0].split("\t")[0].strip()
        if len(segment) >= 2:
            return segment
    return None


def _truncate_at_next_label(candidate: str) -> str:
    """Cut a captured value at the start of the next field label."""
    best = len(candidate)
    for pat in _STOP_LABELS:
        m = re.search(pat, candidate, re.IGNORECASE)
        if m and m.start() < best:
            best = m.start()
    return candidate[:best].strip().strip(":-|").strip()


def _find_label_value(context: str, label_patterns: list, value_pattern) -> Optional[str]:
    """Find a value that follows one of the given label patterns."""
    for pat in label_patterns:
        m = re.search(pat + r"\s*[:–-]?\s*([^\n]{1,120})", context, re.IGNORECASE)
        if m:
            candidate = _truncate_at_next_label(m.group(1).strip())
            if value_pattern:
                vm = value_pattern.search(candidate)
                if vm:
                    return vm.group(0).strip()
            return candidate
    return None


def _rule_based_extract(context: str) -> InvoiceExtraction:
    if not context:
        return InvoiceExtraction()

    flat = re.sub(r"\s+", " ", context)

    invoice_number = _find_label_value(
        flat,
        [r"invoice\s*(?:#|no|number|num)", r"inv\s*(?:#|no)"],
        None,
    )
    if invoice_number:
        invoice_number = invoice_number.split()[0].strip().rstrip(".")

    vendor_name = _find_label_value(
        flat,
        [r"vendor", r"bill\s*from", r"issued\s*by"],
        None,
    )
    if not vendor_name:
        vendor_name = _first_line_vendor(context)

    invoice_date = _find_label_value(
        flat,
        [r"invoice\s*date", r"date\s*of\s*issue", r"(?<!due\s)\bdate\b"],
        _DATE_RE,
    )
    due_date = _find_label_value(
        flat,
        [r"due\s*date", r"payment\s*due"],
        _DATE_RE,
    )

    subtotal = _find_label_value(flat, [r"subtotal"], _CURRENCY_RE)
    tax_amount = _find_label_value(flat, [r"tax", r"vat", r"gst"], _CURRENCY_RE)
    total_amount = _find_label_value(
        flat,
        [r"\btotal\b", r"balance\s*due", r"amount\s*due", r"grand\s*total"],
        _CURRENCY_RE,
    )
    payment_terms = _find_label_value(flat, [r"payment\s*terms", r"terms"], None)

    return InvoiceExtraction(
        invoice_number=invoice_number,
        vendor_name=vendor_name,
        invoice_date=invoice_date,
        due_date=due_date,
        subtotal=_to_float(subtotal),
        tax_amount=_to_float(tax_amount),
        total_amount=_to_float(total_amount),
        payment_terms=payment_terms,
    )


def _to_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    cleaned = re.sub(r"[^\d\.]", "", value)
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None

