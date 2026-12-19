export type RegionType = "us-east" | "eu-west" | "ap-south";
export type LatencyStatus = "optimal" | "warning" | "bottleneck";

export interface ComponentProfile {
  id: string;
  name: string;
  stage: "vad" | "asr" | "llm" | "tts";
  mean_ms: number;
  std_ms: number;
  cost_per_min_usd: number;
  accuracy_score: number;
  streaming_native: boolean;
  notes: string;
}

export interface SampleUtterance {
  label: string;
  text: string;
  barge_in_suggested: boolean;
}

export interface PersonaProfile {
  id: string;
  name: string;
  role: string;
  channel: string;
  description: string;
  system_prompt_summary: string;
  states: string[];
  required_slots: string[];
  opening_line: string;
  sample_utterances: SampleUtterance[];
}

export interface RegionProfile {
  id: RegionType;
  label: string;
  mean_jitter_ms: number;
  std_jitter_ms: number;
}

export interface PipelineConfig {
  vad_id: string;
  asr_id: string;
  llm_id: string;
  tts_id: string;
  webrtc_region: RegionType;
  sla_target_ms: number;
  enable_barge_in_guard: boolean;
}

export interface PresetsResponse {
  personas: PersonaProfile[];
  vad_providers: ComponentProfile[];
  asr_providers: ComponentProfile[];
  llm_providers: ComponentProfile[];
  tts_providers: ComponentProfile[];
  regions: RegionProfile[];
  default_pipeline: PipelineConfig;
}

export interface LatencyStage {
  stage: string;
  provider: string;
  ms: number;
  share_pct: number;
  status: LatencyStatus;
}

export interface BargeInTelemetry {
  triggered: boolean;
  detection_ms: number;
  tts_cancel_ms: number;
  audio_buffer_flushed_ms: number;
  recovered: boolean;
  strategy: string;
}

export interface GuardrailResult {
  passed: boolean;
  flags: string[];
  pii_redacted: boolean;
  hallucination_risk: "low" | "medium" | "high";
}

export interface SimulateTurnRequest {
  persona_id: string;
  utterance: string;
  current_state?: string | null;
  known_slots: Record<string, unknown>;
  turn_index: number;
  simulate_barge_in: boolean;
  pipeline: PipelineConfig;
}

export interface SimulateTurnResponse {
  turn_id: string;
  turn_index: number;
  persona_id: string;
  user_transcript: string;
  asr_confidence: number;
  agent_response: string;
  previous_state: string;
  next_state: string;
  state_progress_pct: number;
  intent: string;
  extracted_slots: Record<string, unknown>;
  merged_slots: Record<string, unknown>;
  missing_slots: string[];
  next_action: string;
  latency_breakdown: LatencyStage[];
  total_v2v_ms: number;
  sla_target_ms: number;
  sla_passed: boolean;
  barge_in: BargeInTelemetry;
  guardrail: GuardrailResult;
  turn_cost_usd: number;
  est_cost_per_min_usd: number;
}

export interface PercentileMetrics {
  p50_ms: number;
  p75_ms: number;
  p90_ms: number;
  p99_ms: number;
  mean_ms: number;
  min_ms: number;
  max_ms: number;
}

export interface StageAverage {
  stage: string;
  provider: string;
  mean_ms: number;
  p90_ms: number;
  share_pct: number;
}

export interface StressBenchmarkRequest {
  persona_id: string;
  pipeline: PipelineConfig;
  turns: number;
  barge_in_rate: number;
}

export interface StressBenchmarkResponse {
  persona_id: string;
  turns_simulated: number;
  pipeline_summary: Record<string, string>;
  percentiles: PercentileMetrics;
  sla_500ms_pass_rate: number;
  sla_700ms_pass_rate: number;
  custom_sla_target_ms: number;
  custom_sla_pass_rate: number;
  barge_in_events: number;
  barge_in_recovery_rate: number;
  avg_barge_in_cancel_ms: number;
  cost_per_min_usd: number;
  cost_per_1000_min_usd: number;
  stage_averages: StageAverage[];
  turn_latencies_ms: number[];
  recommendation: string;
}
