"""Research paper extraction schemas for ResearchLens.

Defines nested Pydantic models for structured extraction from scientific papers.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Optional, List
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    """Supported document types."""
    PDF = "pdf"
    XLSX = "xlsx"
    XLS = "xls"


class VerificationStatus(str, Enum):
    """Verification status for extracted fields."""
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    CONFLICTING = "conflicting_evidence"
    MISSING = "missing_evidence"
    NOT_FOUND = "not_found"
    REQUIRES_REVIEW = "requires_review"


class Evidence(BaseModel):
    """Evidence supporting an extracted field.

    Tracks the source text, page location, and confidence for each extracted value.
    """

    source_text: str
    page_number: Optional[int] = None
    section: Optional[str] = None
    table_reference: Optional[str] = None  # e.g. "Table 3", "Section 4.2"
    confidence: Optional[float] = None  # LLM-derived confidence, not factual verification


class ExtractedField(BaseModel):
    """A single extracted field with evidence and verification status."""

    field_name: str
    value: Optional[Any] = None
    status: VerificationStatus = VerificationStatus.MISSING
    evidence: Optional[Evidence] = None
    source_ref: Optional[str] = None  # e.g. "Page 4", "Table 2"


class PaperMetadata(BaseModel):
    """Metadata extracted from a research paper's title page/abstract."""

    title: Optional[str] = None
    authors: Optional[List[str]] = None
    publication_year: Optional[int] = None
    doi: Optional[str] = None
    abstract: Optional[str] = None
    keywords: Optional[List[str]] = None
    publication_venue: Optional[str] = None  # journal, conference, arXiv


class ResearchObjective(BaseModel):
    """The problem being addressed and research motivation."""

    problem_statement: Optional[str] = None
    research_motivation: Optional[str] = None
    main_contributions: Optional[List[str]] = None
    research_questions: Optional[List[str]] = None


class ModelArchitecture(BaseModel):
    """A model architecture described in the paper."""

    architecture_name: str
    architecture_type: Optional[str] = None  # e.g., "CNN", "Transformer", "RNN"
    novelty: Optional[str] = None  # What's novel about this architecture
    key_components: Optional[List[str]] = None


class DatasetDescription(BaseModel):
    """A dataset used in the paper."""

    dataset_name: str
    dataset_description: Optional[str] = None
    num_samples: Optional[int] = None
    num_patients: Optional[int] = None  # for medical datasets
    num_classes: Optional[int] = None
    input_characteristics: Optional[str] = None  # e.g., "12-lead ECG, 500Hz"
    sampling_frequency: Optional[float] = None  # e.g., 500.0
    train_val_test_split: Optional[str] = None  # e.g., "70/15/15"


class ExperimentalSetup(BaseModel):
    """Experimental configuration for a study."""

    train_val_test_split: Optional[str] = None
    cross_validation_folds: Optional[int] = None
    hyperparameters: Optional[dict] = None
    preprocessing: Optional[str] = None


class ExperimentResult(BaseModel):
    """A single experiment's results within a paper.

    A paper may contain multiple experiments; each gets its own record.
    """

    experiment_id: Optional[str] = None
    model_architecture: ModelArchitecture
    dataset: DatasetDescription
    evaluation_metric: str  # e.g., "Macro F1", "Accuracy", "AUC"
    value: float  # The numerical score
    unit_or_scale: Optional[str] = None  # e.g., "%", "ms", "dB"
    experimental_conditions: Optional[str] = None  # e.g., "patient-independent"
    comparison_baseline: Optional[str] = None  # e.g., "CNN baseline"
    source_table: Optional[str] = None  # e.g. "Table 3"
    source_section: Optional[str] = None


class LimitationsAndFuture(BaseModel):
    """Author-stated limitations and future directions."""

    explicit_limitations: Optional[List[str]] = None
    inferred_limitations: Optional[List[str]] = None
    future_research_directions: Optional[List[str]] = None


class ResearchPaperSchema(BaseModel):
    """Complete structured record for a research paper."""

    paper_id: UUID = Field(default_factory=uuid4)
    filename: str
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)
    processing_status: str = "uploaded"  # uploaded | parsing | extracting | verifying | completed | failed | requires_review

    # Paper metadata
    metadata: PaperMetadata = Field(default_factory=PaperMetadata)

    # Extracted research components
    research_objective: ResearchObjective = Field(default_factory=ResearchObjective)
    methodology: Optional[List[ModelArchitecture]] = Field(default_factory=list)
    experimental_setups: Optional[List[ExperimentalSetup]] = Field(default_factory=list)

    # Results - list of experiments
    results: List[ExperimentResult] = Field(default_factory=list)

    # Document-level assessments
    limitations_and_future: LimitationsAndFuture = Field(
        default_factory=LimitationsAndFuture
    )

    # Verification tracking
    field_verifications: List[ExtractedField] = Field(
        default_factory=list
    )  # all extracted fields with status

    # Persistence
    pdf_path: Optional[str] = None  # path to uploaded PDF
    table_paths: List[str] = Field(default_factory=list)  # paths to extracted tables