"""Pydantic schemas for VoiceFlow AI real-time voice agent workbench."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


StageType = Literal["vad", "asr", "llm", "tts"]
RegionType = Literal["us-east", "eu-west", "ap-south"]
LatencyStatus = Literal["optimal", "warning", "bottleneck"]
RiskLevel = Literal["low", "medium", "high"]


class ComponentProfile(BaseModel):
    id: str
    name: str
    stage: StageType
    mean_ms: float
    std_ms: float
    cost_per_min_usd: float
    accuracy_score: float = Field(ge=0.0, le=100.0)
    streaming_native: bool = True
    notes: str


class SampleUtterance(BaseModel):
    label: str
    text: str
    barge_in_suggested: bool = False


class PersonaProfile(BaseModel):
    id: str
    name: str
    role: str
    channel: str
    description: str
    system_prompt_summary: str
    states: list[str]
    required_slots: list[str]
    opening_line: str
    sample_utterances: list[SampleUtterance]


class RegionProfile(BaseModel):
    id: RegionType
    label: str
    mean_jitter_ms: float
    std_jitter_ms: float


class PresetsResponse(BaseModel):
    personas: list[PersonaProfile]
    vad_providers: list[ComponentProfile]
    asr_providers: list[ComponentProfile]
    llm_providers: list[ComponentProfile]
    tts_providers: list[ComponentProfile]
    regions: list[RegionProfile]
    default_pipeline: PipelineConfig


class PipelineConfig(BaseModel):
    vad_id: str = "silero_vad_v5"
    asr_id: str = "deepgram_nova_3"
    llm_id: str = "gemini_2_5_flash"
    tts_id: str = "elevenlabs_flash_v2_5"
    webrtc_region: RegionType = "us-east"
    sla_target_ms: int = Field(default=500, ge=250, le=1500)
    enable_barge_in_guard: bool = True


class SimulateTurnRequest(BaseModel):
    persona_id: str = "outbound_lead_qual"
    utterance: str = Field(..., min_length=1, max_length=1000)
    current_state: str | None = None
    known_slots: dict[str, Any] = Field(default_factory=dict)
    turn_index: int = Field(default=1, ge=1, le=500)
    simulate_barge_in: bool = False
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    seed: int | None = None


class LatencyStage(BaseModel):
    stage: str
    provider: str
    ms: float
    share_pct: float
    status: LatencyStatus


class BargeInTelemetry(BaseModel):
    triggered: bool
    detection_ms: float = 0.0
    tts_cancel_ms: float = 0.0
    audio_buffer_flushed_ms: float = 0.0
    recovered: bool = True
    strategy: str = "idle"


class GuardrailResult(BaseModel):
    passed: bool
    flags: list[str] = Field(default_factory=list)
    pii_redacted: bool = False
    hallucination_risk: RiskLevel = "low"


class SimulateTurnResponse(BaseModel):
    turn_id: str
    turn_index: int
    persona_id: str
    user_transcript: str
    asr_confidence: float
    agent_response: str
    previous_state: str
    next_state: str
    state_progress_pct: float
    intent: str
    extracted_slots: dict[str, Any]
    merged_slots: dict[str, Any]
    missing_slots: list[str]
    next_action: str
    latency_breakdown: list[LatencyStage]
    total_v2v_ms: float
    sla_target_ms: int
    sla_passed: bool
    barge_in: BargeInTelemetry
    guardrail: GuardrailResult
    turn_cost_usd: float
    est_cost_per_min_usd: float


class StressBenchmarkRequest(BaseModel):
    persona_id: str = "outbound_lead_qual"
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    turns: int = Field(default=25, ge=5, le=200)
    barge_in_rate: float = Field(default=0.24, ge=0.0, le=0.8)
    seed: int | None = None


class PercentileMetrics(BaseModel):
    p50_ms: float
    p75_ms: float
    p90_ms: float
    p99_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float


class StageAverage(BaseModel):
    stage: str
    provider: str
    mean_ms: float
    p90_ms: float
    share_pct: float


class StressBenchmarkResponse(BaseModel):
    persona_id: str
    turns_simulated: int
    pipeline_summary: dict[str, str]
    percentiles: PercentileMetrics
    sla_500ms_pass_rate: float
    sla_700ms_pass_rate: float
    custom_sla_target_ms: int
    custom_sla_pass_rate: float
    barge_in_events: int
    barge_in_recovery_rate: float
    avg_barge_in_cancel_ms: float
    cost_per_min_usd: float
    cost_per_1000_min_usd: float
    stage_averages: list[StageAverage]
    turn_latencies_ms: list[float]
    recommendation: str


# Resolve forward reference in PresetsResponse
PresetsResponse.model_rebuild()
