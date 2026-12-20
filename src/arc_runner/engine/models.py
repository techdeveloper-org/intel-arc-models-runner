"""Data transfer objects and schemas for model execution and token streaming.

Defines strongly-typed Pydantic schemas for generation parameters, token chunks,
hardware telemetry, and key-value memory allocations.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator

from arc_runner.core.constants import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)


class ModelPrecision(str, Enum):
    """Weight and activation quantization precision formats."""

    INT4 = "INT4"
    INT8 = "INT8"
    FP16 = "FP16"
    FP32 = "FP32"


class LoRAAdapterSpec(BaseModel):
    """User-requested adapter binding with scaling weight multiplier."""

    name: str = Field(..., description="Name or identifier of the LoRA adapter")
    scale: float = Field(default=1.0, ge=0.0, le=2.0, description="Linear blending scale factor lambda")
    path: Optional[str] = Field(default=None, description="Optional explicit filesystem path to adapter directory")


class GenerationConfig(BaseModel):
    """Execution parameters controlling token sampling and decoding."""

    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=1, le=32768, description="Maximum tokens to generate")
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0, description="Sampling randomness modulation")
    top_p: float = Field(default=DEFAULT_TOP_P, gt=0.0, le=1.0, description="Nucleus sampling probability mass threshold")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, description="Top-k filtering vocabulary cutoff")
    repetition_penalty: float = Field(default=DEFAULT_REPETITION_PENALTY, ge=1.0, le=2.0, description="Logit penalty for repeated tokens")
    stop_strings: List[str] = Field(default_factory=list, description="Sequences that immediately halt generation")
    stop_token_ids: List[int] = Field(default_factory=list, description="Token IDs that halt generation")
    apply_chat_template: bool = Field(
        default=False,
        description="Whether the pipeline applies the model chat template; False for prompts the caller already rendered",
    )
    structured_json_schema: Optional[str] = Field(
        default=None,
        description="JSON schema that constrains the generated output to one valid JSON document; None leaves decoding free",
    )

    @field_validator("stop_strings")
    @classmethod
    def stop_strings_must_be_nonempty(cls, v: List[str]) -> List[str]:
        """Reject stop_strings containing empty or whitespace-only elements.

        Args:
            v: The stop_strings value to validate.

        Returns:
            The validated list.

        Raises:
            ValueError: If any element is empty or whitespace-only.
        """
        for s in v:
            if not s or not s.strip():
                raise ValueError("stop_strings elements must be non-empty and not whitespace-only")
        return v
    stream: bool = Field(default=False, description="Whether to stream tokens incrementally")
    adapters: Optional[List[LoRAAdapterSpec]] = Field(default=None, description="Active LoRA adapters to compose during generation")


class TokenChunk(BaseModel):
    """Incremental token emission payload yielded during streaming generation."""

    text: str = Field(default="", description="Decoded string delta for this token")
    token_id: Optional[int] = Field(default=None, description="Vocabulary token integer index")
    seq_id: Optional[str] = Field(default=None, description="Sequence identifier for continuous batch routing")
    is_finished: bool = Field(default=False, description="True if generation has concluded")
    finish_reason: Optional[str] = Field(default=None, description="Completion reason (stop, length, cancelled)")
    prompt_tokens: Optional[int] = Field(default=None, description="Total input prompt token count")
    completion_tokens: Optional[int] = Field(default=None, description="Tokens generated so far")


class EngineTelemetry(BaseModel):
    """Inference execution metrics and throughput telemetry."""

    model_id: str = Field(default="", description="Identifier of the executed model")
    device: str = Field(default="", description="Target silicon device utilized")
    ttft_ms: float = Field(default=0.0, description="Time to first token in milliseconds")
    tokens_per_second: float = Field(default=0.0, description="Decoding rate excluding prefill")
    total_tokens: int = Field(default=0, description="Total tokens generated in this request")
    total_latency_ms: float = Field(default=0.0, description="Total end-to-end wall-clock duration in milliseconds")
    is_speculative: bool = Field(default=False, description="True if speculative decoding was active")
    draft_device: str = Field(default="", description="Silicon device executing draft model")
    draft_tokens_total: int = Field(default=0, description="Total draft tokens proposed across generation")
    accepted_tokens_total: int = Field(default=0, description="Total draft tokens accepted by target model")
    acceptance_rate: float = Field(default=0.0, description="Empirical acceptance rate alpha in [0.0, 1.0]")
    speculative_speedup: float = Field(default=1.0, description="Effective throughput speedup factor over baseline")
    metrics_source: str = Field(
        default="unavailable",
        description="Origin of timing values: ov_perf_metrics, wallclock_stream, or unavailable",
    )
    is_estimate: bool = Field(default=False, description="True if values are wall-clock approximations, not engine counters")
    is_ttft_valid: bool = Field(default=False, description="True if ttft_ms was measured and may be reported")
    is_tps_valid: bool = Field(default=False, description="True if tokens_per_second was measured and may be reported")
    prompt_tokens: int = Field(default=0, description="Prompt tokens counted by the model tokenizer, 0 if not measured")
    tpot_ms: float = Field(default=0.0, description="Mean time per output token reported by the engine, 0 if not measured")
    decode_tokens_per_second: float = Field(
        default=0.0,
        description="(generated tokens - 1) / (generate duration - TTFT), derived only from documented engine counters; 0 if not derivable",
    )
    kv_cache_precision: str = Field(default="", description="KV cache precision requested for the pipeline, empty for the runtime default")
    governor_active: bool = Field(default=False, description="True if WindowsSystemGovernor was active during execution")
    circuit_breaker_tripped: bool = Field(default=False, description="True if low acceptance rate triggered pure autoregressive fallback")
    npu_active: bool = Field(default=False, description="True if Intel NPU is actively engaged in draft or fused execution")
    fused_silicon_tier: str = Field(default="", description="Detected heterogeneous silicon execution profile")


class SpeculativeConfig(BaseModel):
    """Configuration parameters for heterogeneous dual-silicon speculative decoding."""

    draft_model_path: str = Field(default="", description="Filesystem directory containing OpenVINO IR draft model; empty if prompt_lookup is True")
    draft_device: str = Field(default="NPU", description="Silicon target for draft generation (NPU, GPU, CPU)")
    num_assistant_tokens: int = Field(default=4, ge=1, le=16, description="Lookahead gamma count of draft tokens to propose per step")
    assistant_confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Early stopping probability threshold for draft predictions")
    dynamic_gamma: bool = Field(default=True, description="Whether to dynamically adapt gamma based on acceptance rate")
    min_gamma: int = Field(default=1, ge=1, le=8, description="Minimum allowable lookahead horizon under dynamic adaptation")
    max_gamma: int = Field(default=8, ge=2, le=16, description="Maximum allowable lookahead horizon under dynamic adaptation")
    prompt_lookup: bool = Field(default=False, description="Enable prompt-lookup n-gram speculative decoding without a separate draft model")
    max_ngram_size: int = Field(default=3, ge=1, le=8, description="Maximum n-gram size for prompt lookup speculative proposals")
    draft_properties: Dict[str, Any] = Field(default_factory=dict, description="Device compilation properties specific to the draft model")
    colocate_on_gpu: bool = Field(default=False, description="Co-locate draft and verifier on Arc GPU for zero-copy memory transfers")
    gpu_queue_throttle: str = Field(default="LOW", description="GPU command queue throttling hint (LOW, MEDIUM, HIGH)")
    circuit_breaker_threshold: float = Field(default=0.55, ge=0.0, le=1.0, description="Rolling acceptance rate threshold below which speculative mode falls back to autoregression")
    npu_target: bool = Field(default=True, description="Attempt draft offload to Intel AI Boost NPU when detected")
    npu_fallback_to_cpu: bool = Field(default=True, description="Gracefully fall back to CPU pinned threads if NPU compilation fails")
    npu_quantization_mode: str = Field(default="AUTO", description="Quantization expectation for NPU: INT4_SYM, INT8, or AUTO")



class KVAllocation(BaseModel):
    """Memory reservation tracking for active KV-cache sequences."""

    allocation_id: str = Field(..., description="Unique UUID for this reservation")
    prompt_tokens: int = Field(..., description="Prompt token count allocated")
    reserved_new_tokens: int = Field(..., description="Headroom reserved for generated tokens")
    total_tokens: int = Field(..., description="Combined sequence length reserved")
    memory_footprint_mb: float = Field(..., description="Estimated memory footprint in megabytes")
    is_active: bool = Field(default=True, description="True if buffer is currently allocated")
    footprint_from_model_config: bool = Field(
        default=False,
        description="True when the footprint used layers, KV heads and head dim read from the model config; False when the legacy 28/8/128 assumption was used",
    )


def validate_generation_config(config: GenerationConfig) -> None:
    """Re-check sampling bounds for configs that bypassed pydantic validation (for example model_construct).

    Args:
        config: Engine sampling configuration.

    Raises:
        ConfigurationError: If max_new_tokens, temperature or top_p is outside its valid range.
    """
    from arc_runner.core.exceptions import ConfigurationError

    if not isinstance(config.max_new_tokens, int) or config.max_new_tokens < 1:
        raise ConfigurationError(f"invalid max_new_tokens {config.max_new_tokens!r}: must be an integer >= 1")
    if not isinstance(config.temperature, (int, float)) or not 0.0 <= config.temperature <= 2.0:
        raise ConfigurationError(f"invalid temperature {config.temperature!r}: must be within [0, 2]")
    if not isinstance(config.top_p, (int, float)) or not 0.0 < config.top_p <= 1.0:
        raise ConfigurationError(f"invalid top_p {config.top_p!r}: must be within (0, 1]")
