"""Single source of truth for the Assignment 1B V4 experiment.

Phase 0 freezes the project layout, model choices, dataset targets, disclaimer,
and required decoding configurations. Clinical prompts are deliberately not
written here: they are authored from the cleaned corpus in Phases 3-4 and then
frozen in the files under ``prompts/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Paths:
    """Canonical paths used by all phases."""

    root: Path = PROJECT_ROOT
    domain_corpus: Path = PROJECT_ROOT / "domain_corpus"
    raw_pdfs: Path = PROJECT_ROOT / "data" / "raw_pdfs"
    raw_text: Path = PROJECT_ROOT / "data" / "raw_text"
    authored_pairs: Path = PROJECT_ROOT / "data" / "authored_pairs.json"
    instruction_dataset: Path = PROJECT_ROOT / "instruction_dataset.jsonl"
    train_dataset: Path = PROJECT_ROOT / "data" / "train.jsonl"
    eval_dataset: Path = PROJECT_ROOT / "data" / "eval.jsonl"
    dataset_audit_json: Path = (
        PROJECT_ROOT / "artifacts" / "manifests" / "dataset_audit.json"
    )
    dataset_rows_csv: Path = (
        PROJECT_ROOT / "artifacts" / "manifests" / "dataset_rows.csv"
    )
    spotcheck_sample_json: Path = (
        PROJECT_ROOT / "artifacts" / "manifests" / "spot_check_sample.json"
    )
    dataset_report: Path = (
        PROJECT_ROOT / "artifacts" / "reports" / "dataset_quality.md"
    )
    prompts: Path = PROJECT_ROOT / "prompts"
    baseline_dir: Path = PROJECT_ROOT / "artifacts" / "baseline"
    baseline_architecture_json: Path = (
        PROJECT_ROOT / "artifacts" / "baseline" / "architecture.json"
    )
    baseline_outputs_json: Path = (
        PROJECT_ROOT / "artifacts" / "baseline" / "outputs.json"
    )
    baseline_outputs_csv: Path = (
        PROJECT_ROOT / "artifacts" / "baseline" / "outputs.csv"
    )
    baseline_preflight_json: Path = (
        PROJECT_ROOT / "artifacts" / "baseline" / "preflight.json"
    )
    baseline_report: Path = (
        PROJECT_ROOT / "artifacts" / "reports" / "baseline_report.md"
    )
    training_dir: Path = PROJECT_ROOT / "artifacts" / "training"
    training_preflight_json: Path = (
        PROJECT_ROOT / "artifacts" / "training" / "preflight.json"
    )
    training_summary_json: Path = (
        PROJECT_ROOT / "artifacts" / "training" / "training_summary.json"
    )
    training_log_history_json: Path = (
        PROJECT_ROOT / "artifacts" / "training" / "log_history.json"
    )
    training_loss_csv: Path = (
        PROJECT_ROOT / "artifacts" / "training" / "loss_history.csv"
    )
    training_tokenized_rows_csv: Path = (
        PROJECT_ROOT / "artifacts" / "training" / "tokenized_rows.csv"
    )
    training_report: Path = (
        PROJECT_ROOT / "artifacts" / "reports" / "qlora_training.md"
    )
    evaluation_dir: Path = PROJECT_ROOT / "artifacts" / "evaluation"
    adapter_eval_preflight_json: Path = (
        PROJECT_ROOT / "artifacts" / "evaluation" / "preflight.json"
    )
    adapter_outputs_json: Path = (
        PROJECT_ROOT / "artifacts" / "evaluation" / "adapter_outputs.json"
    )
    adapter_outputs_csv: Path = (
        PROJECT_ROOT / "artifacts" / "evaluation" / "adapter_outputs.csv"
    )
    comparison_metrics_json: Path = (
        PROJECT_ROOT / "artifacts" / "evaluation" / "comparison_metrics.json"
    )
    comparison_metrics_csv: Path = (
        PROJECT_ROOT / "artifacts" / "evaluation" / "comparison_metrics.csv"
    )
    qualitative_review_template_json: Path = (
        PROJECT_ROOT / "artifacts" / "evaluation" / "qualitative_review_template.json"
    )
    adapter_evaluation_report: Path = (
        PROJECT_ROOT / "artifacts" / "reports" / "adapter_evaluation.md"
    )
    decoding_preflight_json: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "decoding_preflight.json"
    )
    decoding_outputs_json: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "decoding_outputs.json"
    )
    decoding_runs_csv: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "decoding_runs.csv"
    )
    decoding_summary_csv: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "decoding_summary.csv"
    )
    decoding_analysis_template_json: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "deployment_analysis_template.json"
    )
    decoding_report: Path = (
        PROJECT_ROOT / "artifacts" / "reports" / "decoding_comparison.md"
    )
    speculative_preflight_json: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "speculative_preflight.json"
    )
    speculative_outputs_json: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "speculative_outputs.json"
    )
    speculative_runs_csv: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "speculative_runs.csv"
    )
    speculative_summary_csv: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "speculative_summary.csv"
    )
    speculative_observations_template_json: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "speculative_observations_template.json"
    )
    speculative_report: Path = (
        PROJECT_ROOT / "artifacts" / "reports" / "speculative_decoding.md"
    )
    quantization_preflight_json: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "quantization_preflight.json"
    )
    production_outputs_json: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "production_outputs.json"
    )
    production_runs_csv: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "production_runs.csv"
    )
    production_summary_csv: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "production_summary.csv"
    )
    production_quality_template_json: Path = (
        PROJECT_ROOT / "artifacts" / "benchmark_runs" / "production_quality_review_template.json"
    )
    quantization_report: Path = (
        PROJECT_ROOT / "artifacts" / "reports" / "quantization_cost.md"
    )
    source_catalog: Path = PROJECT_ROOT / "source_catalog.json"
    source_manifest_json: Path = (
        PROJECT_ROOT / "artifacts" / "manifests" / "source_manifest.json"
    )
    source_manifest_csv: Path = (
        PROJECT_ROOT / "artifacts" / "manifests" / "source_manifest.csv"
    )
    intake_report: Path = PROJECT_ROOT / "artifacts" / "reports" / "source_intake.md"
    corpus_report: Path = PROJECT_ROOT / "artifacts" / "reports" / "corpus_cleaning.md"
    cleaning_stats_json: Path = (
        PROJECT_ROOT / "artifacts" / "manifests" / "corpus_cleaning.json"
    )
    cleaning_stages_csv: Path = (
        PROJECT_ROOT / "artifacts" / "manifests" / "cleaning_stages.csv"
    )
    page_disposition_csv: Path = (
        PROJECT_ROOT / "artifacts" / "manifests" / "page_disposition.csv"
    )
    cleaned_manifest_csv: Path = (
        PROJECT_ROOT / "artifacts" / "manifests" / "cleaned_corpus_manifest.csv"
    )
    artifacts: Path = PROJECT_ROOT / "artifacts"
    adapter: Path = PROJECT_ROOT / "artifacts" / "adapter_b"
    manifests: Path = PROJECT_ROOT / "artifacts" / "manifests"
    benchmark_runs: Path = PROJECT_ROOT / "artifacts" / "benchmark_runs"
    reports: Path = PROJECT_ROOT / "artifacts" / "reports"

    def directories(self) -> tuple[Path, ...]:
        """Return every directory that must exist before experiments begin."""

        return (
            self.root,
            self.domain_corpus,
            self.raw_pdfs,
            self.raw_text,
            self.prompts,
            self.baseline_dir,
            self.training_dir,
            self.evaluation_dir,
            self.artifacts,
            self.adapter,
            self.manifests,
            self.benchmark_runs,
            self.reports,
        )

    def ensure_directories(self) -> None:
        for directory in self.directories():
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ExecutionProfile:
    """Planned paid GPU profile used for the production-cost calculation."""

    name: str = "t4_16gb"
    gpu_label: str = "NVIDIA T4"
    # Nominal 16 GB T4 cards expose 15,360 MiB (= 15 GiB) to CUDA.
    vram_gib: float = 15.0
    hourly_rate_inr: float = 3.50
    alternative_gpu_label: str = "NVIDIA A100"
    alternative_hourly_rate_inr: float = 12.00


@dataclass(frozen=True)
class ModelConfig:
    """Pinned Hugging Face model choices."""

    target_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    target_revision: str = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    target_num_parameters: int = 1543714304
    draft_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    draft_revision: str = "7ae557604adf67be50417f59c2c2f167def9a775"
    draft_num_parameters: int = 494032768
    tokenizer_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dtype: str = "bfloat16"
    quantization: str = "nf4"
    trust_remote_code: bool = False
    use_native_chat_template: bool = True
    system_prompt_for_baseline: bool = False


@dataclass(frozen=True)
class AdapterConfig:
    """Selected QLoRA adapter: Adapter B (balanced)."""

    name: str = "B"
    r: int = 16
    lora_alpha: int = 32
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass(frozen=True)
class TrainingConfig:
    """Starting QLoRA settings; final values must be reported in the notebook."""

    max_seq_length: int = 1024
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    max_grad_norm: float = 0.3
    optimizer: str = "paged_adamw_8bit"
    gradient_checkpointing: bool = True


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset targets and mandatory response requirements."""

    expected_pairs: int = 50
    train_fraction: float = 0.8
    train_count: int = 40
    eval_count: int = 10
    split_seed: int = 42
    min_response_words: int = 30
    min_substantive_sentences: int = 1
    max_substantive_sentences: int = 3
    max_verbatim_word_ngram: int = 8
    max_template_share: float = 0.20
    spotcheck_count: int = 15
    spotcheck_seed: int = 20261218
    question_types: tuple[str, ...] = (
        "factual",
        "procedural",
        "comparative",
    )
    disclaimer: str = (
        "This output is for educational/reference purposes only and must not "
        "replace professional clinical judgment."
    )


@dataclass(frozen=True)
class PromptConfig:
    """Prompt counts fixed by the brief; prompt text is authored later."""

    baseline_count: int = 3
    production_count: int = 10
    baseline_registry: Path = PROJECT_ROOT / "prompts" / "baseline_prompts.json"
    production_registry: Path = PROJECT_ROOT / "prompts" / "production_prompts.json"


@dataclass(frozen=True)
class CorpusConfig:
    """Thresholds and deterministic methods for corpus cleaning."""

    min_document_word_tokens: int = 2000
    min_page_word_tokens: int = 30
    shingle_size_words: int = 5
    page_minhash_k: int = 64
    document_minhash_k: int = 256
    minhash_candidate_floor: float = 0.45
    near_duplicate_jaccard_threshold: float = 0.95
    language_code: str = "en"
    language_windows: int = 5
    language_window_chars: int = 6000
    min_english_windows: int = 3
    min_mean_language_probability: float = 0.80


@dataclass(frozen=True)
class DecodingSettings:
    """One configuration from the Part C decoding comparison."""

    name: str
    do_sample: bool = False
    num_beams: int = 1
    top_k: int = 0
    top_p: float = 1.0
    temperature: float = 1.0
    repetition_penalty: float = 1.0
    num_return_sequences: int = 1


DECODING_CONFIGS: tuple[DecodingSettings, ...] = (
    DecodingSettings(name="greedy", do_sample=False),
    DecodingSettings(name="beam_search", do_sample=False, num_beams=4),
    DecodingSettings(name="top_k", do_sample=True, top_k=50),
    DecodingSettings(name="top_p", do_sample=True, top_k=0, top_p=0.9),
    DecodingSettings(
        name="temperature_low_0p3", do_sample=True, top_k=0, temperature=0.3
    ),
    DecodingSettings(
        name="temperature_medium_0p7", do_sample=True, top_k=0, temperature=0.7
    ),
    DecodingSettings(
        name="temperature_high_1p2", do_sample=True, top_k=0, temperature=1.2
    ),
)


@dataclass(frozen=True)
class ExperimentConfig:
    """All frozen project-level choices."""

    project_name: str = "Assignment1B-V4-ClinicalProtocolLookup"
    variant: str = "V4"
    domain: str = "Clinical Protocol Lookup"
    seed: int = 42
    max_new_tokens: int = 150
    paths: Paths = field(default_factory=Paths)
    execution_profile: ExecutionProfile = field(default_factory=ExecutionProfile)
    model: ModelConfig = field(default_factory=ModelConfig)
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    prompts: PromptConfig = field(default_factory=PromptConfig)
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    decoding: tuple[DecodingSettings, ...] = DECODING_CONFIGS

    def validation_errors(self) -> list[str]:
        """Return configuration problems, if any."""

        errors: list[str] = []
        if self.seed < 0:
            errors.append("seed must be non-negative")
        if self.adapter.name != "B":
            errors.append("this experiment is configured for Adapter B only")
        if self.adapter.r != 16 or self.adapter.lora_alpha != 32:
            errors.append("Adapter B must use r=16 and lora_alpha=32")
        if set(self.adapter.target_modules) != {"q_proj", "v_proj"}:
            errors.append("Adapter B target modules must be q_proj and v_proj")
        if self.dataset.train_count + self.dataset.eval_count != self.dataset.expected_pairs:
            errors.append("train_count + eval_count must equal expected_pairs")
        if abs(self.dataset.train_count / self.dataset.expected_pairs - 0.8) > 1e-9:
            errors.append("the planned split must be exactly 80/20")
        if len(self.decoding) != 7:
            errors.append("Part C must contain seven decoding configurations")
        names = [item.name for item in self.decoding]
        if len(set(names)) != len(names):
            errors.append("decoding configuration names must be unique")
        if self.model.target_id == self.model.draft_id:
            errors.append("draft model must be smaller than and distinct from target")
        if self.model.tokenizer_id != self.model.target_id:
            errors.append("tokenizer must be the chosen target model's tokenizer")
        if not self.dataset.disclaimer.endswith("judgment."):
            errors.append("the mandatory disclaimer must be complete")
        if self.prompts.baseline_count != 3:
            errors.append("the brief fixes three baseline prompts")
        if self.prompts.production_count != 10:
            errors.append("Part C Step 3 fixes ten production prompts")
        if self.corpus.min_page_word_tokens >= self.corpus.min_document_word_tokens:
            errors.append("page length threshold must be below document threshold")
        if not 0 < self.corpus.near_duplicate_jaccard_threshold <= 1:
            errors.append("near-duplicate Jaccard threshold must be in (0, 1]")
        if self.corpus.min_english_windows > self.corpus.language_windows:
            errors.append("English-window requirement exceeds configured windows")
        return errors

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot for the experiment record."""

        def convert(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [convert(item) for item in value]
            return value

        return convert(asdict(self))


CONFIG = ExperimentConfig()


if __name__ == "__main__":
    import json
    import sys

    problems = CONFIG.validation_errors()
    print(json.dumps(CONFIG.to_dict(), indent=2))
    if problems:
        print("CONFIG VALIDATION FAILED: " + "; ".join(problems), file=sys.stderr)
        raise SystemExit(1)
    print("CONFIG VALIDATION PASSED")
