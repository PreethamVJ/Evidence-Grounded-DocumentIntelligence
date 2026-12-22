
    def _build_context(self, full_text: str, sections_to_extract: List[str]) -> str:
        """Build context text from retrieved sections for LLM prompting."""
        if self.retriever is not None:
            gathered = []
            for section in sections_to_extract:
                hits = self.retriever.retrieve(f"{section} research paper", top_k=3)
                for h in hits:
                    text = h.get("text", "")
                    if text.strip():
                        gathered.append(text)
            if gathered:
                seen = set()
                deduped = []
                for g in gathered:
                    key = g[:100] if len(g) > 100 else g
                    if key not in seen:
                        seen.add(key)
                        deduped.append(g)
            if deduped:
                return "\n\n".join(deduped)
        return full_text or ""

    def extract_paper(self, document_id: str, full_text: str, sections=None):
        if sections is None:
            sections = ["abstract", "methodology", "results", "limitations"]
        context = self._build_context(full_text, sections)
        logger.info("Extracting research paper fields for document %s", document_id)
        try:
            extraction = self.llm.extract_research_paper(context)
        except Exception as exc:
            logger.warning(
                "LLM research extraction failed (%s); falling back to rule-based", exc
            )
            extraction = self._rule_based_extract(context)
        logger.info(
            "Research extraction complete for %s", document_id
        )
        return extraction

    def _rule_based_extract(self, context: str) -> ResearchPaperSchema:
        from app.schemas.research import (
            PaperMetadata,
            ResearchObjective,
            ModelArchitecture,
            DatasetDescription,
            ExperimentalSetup,
            ExperimentResult,
            LimitationsAndFuture,
        )
        paper = ResearchPaperSchema(paper_id="rule-based", filename="rule-based", processing_status="extracted")
        lines = context.split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.lower().startswith("title:"):
                paper.metadata.title = line.split(":", 1)[1].strip()
            elif line.lower().startswith("authors:"):
                paper.metadata.authors = [a.strip() for a in line.split(":", 1)[1].split(",") if a.strip()]
        objective_text = context.lower()
        if "we address" in objective_text:
            paper.research_objective.problem_statement = "Problem identified from text"
        if "motivation" in objective_text:
            paper.research_objective.research_motivation = "Motivation identified from text"
        objective_text = context.lower()
        if "ptb-xl" in objective_text or "ptb xl" in objective_text:
            from app.schemas.research import DatasetDescription
            ds = DatasetDescription(dataset_name="PTB-XL", dataset_description="PhysioNet PTB-XL dataset")
            if not paper.results:
                from app.schemas.research import ExperimentResult, ModelArchitecture as MA
                if not paper.methodology:
                    paper.methodology = [MA(architecture_name="UNKNOWN")]
                paper.results = [
                    ExperimentResult(
                        experiment_id="rule-based-1",
                        model_architecture=paper.methodology[0],
                        dataset=ds,
                        evaluation_metric="Accuracy",
                        value=0.0,
                        unit_or_scale="%",
                        experimental_conditions="rule-based extraction",
                    )
                ]
        if "limitation" in objective_text:
            paper.limitations_and_future.explicit_limitations = ["Limitations identified from text"]
        return paper

    def extract_from_sections(self, document_id: str, section_texts: dict[str, str]) -> ResearchPaperSchema:
        relevant_sections = []
        for key in ["abstract", "methodology", "results", "limitations"]:
            if key in section_texts and section_texts[key].strip():
                relevant_sections.append(key)
        full_text = "\n\n".join(section_texts.values())
        return self.extract_paper(document_id, full_text, sections=relevant_sections)

from typing import Optional, List

from app.core.logging import logger
from app.extraction.llm import get_llm_provider
from app.retrieval.retriever import Retriever
from app.schemas.research import (
    ResearchPaperSchema,
    PaperMetadata,
    ResearchObjective,
    ModelArchitecture,
    DatasetDescription,
    ExperimentResult,
    LimitationsAndFuture,
    ExtractedField,
    Evidence,
    VerificationStatus,
)