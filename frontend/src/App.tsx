import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  AudioLines,
  BarChart3,
  Bot,
  CheckCircle2,
  Cpu,
  Gauge,
  Mic,
  MicOff,
  Play,
  Radio,
  RotateCcw,
  Send,
  ShieldCheck,
  Sparkles,
  Terminal,
  User,
  Volume2,
  VolumeX,
  Zap,
} from "lucide-react";
import { fetchHealth, fetchPresets, runStressBenchmark, simulateTurn } from "./api";
import type {
  ComponentProfile,
  PersonaProfile,
  PipelineConfig,
  PresetsResponse,
  RegionType,
  SimulateTurnResponse,
  StressBenchmarkResponse,
} from "./types";

type ActiveTab = "simulator" | "benchmark" | "telemetry";

interface SpeechRecognitionInstance {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

const DEFAULT_PIPELINE: PipelineConfig = {
  vad_id: "silero_vad_v5",
  asr_id: "deepgram_nova_3",
  llm_id: "gemini_2_5_flash",
  tts_id: "elevenlabs_flash_v2_5",
  webrtc_region: "us-east",
  sla_target_ms: 500,
  enable_barge_in_guard: true,
};

const QUICK_STACK_PRESETS: Array<{
  label: string;
  badge: string;
  config: Partial<PipelineConfig>;
}> = [
  {
    label: "Ultra-Low Latency",
    badge: "<420ms P50",
    config: {
      vad_id: "webrtc_vad",
      asr_id: "deepgram_nova_3",
      llm_id: "llama_3_3_70b_vllm",
      tts_id: "cartesia_sonic_2",
      webrtc_region: "us-east",
    },
  },
  {
    label: "Balanced LiveKit",
    badge: "Default",
    config: {
      vad_id: "silero_vad_v5",
      asr_id: "deepgram_nova_3",
      llm_id: "gemini_2_5_flash",
      tts_id: "elevenlabs_flash_v2_5",
      webrtc_region: "us-east",
    },
  },
  {
    label: "High-Accuracy Turn",
    badge: "Semantic VAD",
    config: {
      vad_id: "semantic_turn",
      asr_id: "assemblyai_universal_2",
      llm_id: "gpt_4o_mini",
      tts_id: "deepgram_aura_2",
      webrtc_region: "eu-west",
    },
  },
];

function formatStateLabel(state: string): string {
  return state
    .split("_")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function getStageColorClass(stage: string): string {
  if (stage.includes("VAD")) return "bar-vad";
  if (stage.includes("ASR")) return "bar-asr";
  if (stage.includes("LLM")) return "bar-llm";
  if (stage.includes("TTS")) return "bar-tts";
  return "bar-webrtc";
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("simulator");
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [selectedPersonaId, setSelectedPersonaId] = useState<string>("outbound_lead_qual");
  const [pipeline, setPipeline] = useState<PipelineConfig>(DEFAULT_PIPELINE);

  // Live dialogue session state
  const [turns, setTurns] = useState<SimulateTurnResponse[]>([]);
  const [utteranceInput, setUtteranceInput] = useState<string>("");
  const [isSimulating, setIsSimulating] = useState<boolean>(false);
  const [ttsPlaybackEnabled, setTtsPlaybackEnabled] = useState<boolean>(false);
  const [isListening, setIsListening] = useState<boolean>(false);
  const [speechNotice, setSpeechNotice] = useState<string | null>(null);
  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);
  const transcriptFeedRef = useRef<HTMLDivElement | null>(null);

  // Stress benchmark state
  const [benchTurns, setBenchTurns] = useState<number>(25);
  const [benchBargeRate, setBenchBargeRate] = useState<number>(0.24);
  const [benchmark, setBenchmark] = useState<StressBenchmarkResponse | null>(null);
  const [isBenchmarking, setIsBenchmarking] = useState<boolean>(false);

  // Telemetry filter
  const [telemetryFilter, setTelemetryFilter] = useState<"all" | "barge_in" | "sla_breach">("all");

  const activePersona: PersonaProfile | undefined = useMemo(
    () => presets?.personas.find((p) => p.id === selectedPersonaId) ?? presets?.personas[0],
    [presets, selectedPersonaId]
  );

  const personaTurns = useMemo(
    () => turns.filter((t) => t.persona_id === selectedPersonaId),
    [turns, selectedPersonaId]
  );

  const latestTurn = personaTurns[personaTurns.length - 1] ?? null;

  useEffect(() => {
    if (transcriptFeedRef.current) {
      transcriptFeedRef.current.scrollTop = transcriptFeedRef.current.scrollHeight;
    }
  }, [personaTurns.length, selectedPersonaId]);

  const currentState = latestTurn?.next_state ?? activePersona?.states[0] ?? "greeting";
  const knownSlots = latestTurn?.merged_slots ?? {};

  const providerLookup = useMemo(() => {
    const map = new Map<string, ComponentProfile>();
    if (!presets) return map;
    for (const group of [
      presets.vad_providers,
      presets.asr_providers,
      presets.llm_providers,
      presets.tts_providers,
    ]) {
      for (const item of group) {
        map.set(item.id, item);
      }
    }
    return map;
  }, [presets]);

  const estCostPerMin = useMemo(() => {
    const vad = providerLookup.get(pipeline.vad_id)?.cost_per_min_usd ?? 0.0005;
    const asr = providerLookup.get(pipeline.asr_id)?.cost_per_min_usd ?? 0.0059;
    const llm = providerLookup.get(pipeline.llm_id)?.cost_per_min_usd ?? 0.0075;
    const tts = providerLookup.get(pipeline.tts_id)?.cost_per_min_usd ?? 0.032;
    return +(vad + asr + llm + tts + 0.004).toFixed(4);
  }, [pipeline, providerLookup]);

  const speakResponse = useCallback(
    (text: string) => {
      if (!ttsPlaybackEnabled || typeof window === "undefined" || !("speechSynthesis" in window)) {
        return;
      }
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        utter.rate = 1.06;
        window.speechSynthesis.speak(utter);
      } catch {
        // Gracefully ignore synthesis errors in restricted environments
      }
    },
    [ttsPlaybackEnabled]
  );

  const handleRunTurn = useCallback(
    async (
      textOverride?: string,
      simulateBargeIn = false,
      personaOverride?: string,
      pipelineOverride?: PipelineConfig
    ) => {
      const targetPersonaId = personaOverride ?? selectedPersonaId;
      const text = (textOverride ?? utteranceInput).trim();
      if (!text) return;

      const existingForPersona = turns.filter((t) => t.persona_id === targetPersonaId);
      const prev = existingForPersona[existingForPersona.length - 1];

      setIsSimulating(true);
      setErrorMsg(null);
      try {
        const res = await simulateTurn({
          persona_id: targetPersonaId,
          utterance: text,
          current_state: prev?.next_state ?? null,
          known_slots: prev?.merged_slots ?? {},
          turn_index: turns.length + 1,
          simulate_barge_in: simulateBargeIn,
          pipeline: pipelineOverride ?? pipeline,
        });
        setTurns((current) => [...current, res]);
        if (!textOverride) setUtteranceInput("");
        speakResponse(res.agent_response);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to simulate voice turn.");
      } finally {
        setIsSimulating(false);
      }
    },
    [pipeline, selectedPersonaId, speakResponse, turns, utteranceInput]
  );

  const handleRunBenchmark = useCallback(
    async (
      customPipeline?: PipelineConfig,
      customTurns?: number,
      customBargeRate?: number
    ) => {
      setIsBenchmarking(true);
      setErrorMsg(null);
      try {
        const res = await runStressBenchmark({
          persona_id: selectedPersonaId,
          pipeline: customPipeline ?? pipeline,
          turns: customTurns ?? benchTurns,
          barge_in_rate: customBargeRate ?? benchBargeRate,
        });
        setBenchmark(res);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Benchmark failed.");
      } finally {
        setIsBenchmarking(false);
      }
    },
    [benchBargeRate, benchTurns, pipeline, selectedPersonaId]
  );

  // Initial load: fetch health, presets, and seed first realistic turn + benchmark
  useEffect(() => {
    let active = true;
    async function init() {
      try {
        const [healthRes, presetsRes] = await Promise.all([fetchHealth(), fetchPresets()]);
        if (!active) return;
        setBackendHealthy(healthRes.status === "ok");
        setPresets(presetsRes);
        setPipeline(presetsRes.default_pipeline);

        const defaultPersona = presetsRes.personas[0];
        if (defaultPersona && defaultPersona.sample_utterances.length > 0) {
          const [firstTurn, firstBench] = await Promise.all([
            simulateTurn({
              persona_id: defaultPersona.id,
              utterance: defaultPersona.sample_utterances[0].text,
              current_state: defaultPersona.states[0],
              known_slots: {},
              turn_index: 1,
              simulate_barge_in: false,
              pipeline: presetsRes.default_pipeline,
            }),
            runStressBenchmark({
              persona_id: defaultPersona.id,
              pipeline: presetsRes.default_pipeline,
              turns: 25,
              barge_in_rate: 0.24,
            }),
          ]);
          if (!active) return;
          setTurns([firstTurn]);
          setBenchmark(firstBench);
        }
      } catch (err) {
        if (!active) return;
        setBackendHealthy(false);
        setErrorMsg(err instanceof Error ? err.message : "Unable to connect to VoiceFlow API.");
      }
    }
    init();
    return () => {
      active = false;
    };
  }, []);

  const toggleMicrophone = () => {
    if (isListening && recognitionRef.current) {
      recognitionRef.current.stop();
      setIsListening(false);
      return;
    }

    const SpeechCtor =
      (window as unknown as { SpeechRecognition?: new () => SpeechRecognitionInstance }).SpeechRecognition ||
      (window as unknown as { webkitSpeechRecognition?: new () => SpeechRecognitionInstance })
        .webkitSpeechRecognition;

    if (!SpeechCtor) {
      setSpeechNotice("Web Speech API mic is unavailable in this browser — use text or sample chips.");
      return;
    }

    setSpeechNotice(null);
    const recognition = new SpeechCtor();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.lang = "en-US";
    recognition.onresult = (event) => {
      const transcript = event.results[0]?.[0]?.transcript ?? "";
      if (transcript) {
        setUtteranceInput(transcript);
      }
    };
    recognition.onerror = () => {
      setIsListening(false);
      setSpeechNotice("Microphone permission denied or unavailable — type or click a sample chip.");
    };
    recognition.onend = () => {
      setIsListening(false);
    };
    recognitionRef.current = recognition;
    setIsListening(true);
    recognition.start();
  };

  const handleResetPersonaSession = () => {
    setTurns((prev) => prev.filter((t) => t.persona_id !== selectedPersonaId));
    setUtteranceInput("");
    setSpeechNotice(null);
  };

  const handleSelectPersona = (personaId: string) => {
    setSelectedPersonaId(personaId);
    setSpeechNotice(null);
  };

  const handleApplyQuickPreset = (patch: Partial<PipelineConfig>) => {
    const next = { ...pipeline, ...patch };
    setPipeline(next);
    if (activeTab === "benchmark") {
      void handleRunBenchmark(next);
    }
  };

  const filteredTelemetry = useMemo(() => {
    const reversed = [...turns].reverse();
    if (telemetryFilter === "barge_in") {
      return reversed.filter((t) => t.barge_in.triggered);
    }
    if (telemetryFilter === "sla_breach") {
      return reversed.filter((t) => !t.sla_passed);
    }
    return reversed;
  }, [telemetryFilter, turns]);

  const activeRegion = presets?.regions.find((r) => r.id === pipeline.webrtc_region);

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-mark" aria-hidden="true">
            <AudioLines size={20} />
          </div>
          <div className="brand-copy">
            <div className="brand-title-row">
              <h1>VoiceFlow AI</h1>
              <span className="pill pill-cyan">LiveKit · WebRTC · ASR→LLM→TTS</span>
            </div>
            <p className="brand-subtitle">
              Real-Time Voice Agent &amp; Streaming Telemetry Studio
            </p>
          </div>
        </div>

        <div className="topbar-right">
          <div className={`status-badge ${backendHealthy ? "status-online" : "status-checking"}`}>
            <span className="status-dot" />
            <span>{backendHealthy ? "FastAPI Pipeline Live" : "Connecting API..."}</span>
          </div>
          <nav className="tabs-bar" aria-label="Workspace Views">
            <button
              type="button"
              className={`tab-btn ${activeTab === "simulator" ? "active" : ""}`}
              onClick={() => setActiveTab("simulator")}
            >
              <Radio size={15} />
              <span>Live Voice Studio</span>
            </button>
            <button
              type="button"
              className={`tab-btn ${activeTab === "benchmark" ? "active" : ""}`}
              onClick={() => setActiveTab("benchmark")}
            >
              <BarChart3 size={15} />
              <span>SLA Benchmark Lab</span>
            </button>
            <button
              type="button"
              className={`tab-btn ${activeTab === "telemetry" ? "active" : ""}`}
              onClick={() => setActiveTab("telemetry")}
            >
              <Terminal size={15} />
              <span>Telemetry Log ({turns.length})</span>
            </button>
          </nav>
        </div>
      </header>

      {/* Live KPI Ribbon */}
      <section className="kpi-ribbon" aria-label="Pipeline Summary Metrics">
        <div className="kpi-card">
          <div className="kpi-label">
            <Gauge size={14} />
            <span>Last Voice-to-Voice</span>
          </div>
          <div className="kpi-value mono">
            {latestTurn ? `${latestTurn.total_v2v_ms.toFixed(1)} ms` : "—"}
          </div>
          <div className="kpi-sub">
            {latestTurn ? (
              <span className={latestTurn.sla_passed ? "text-emerald" : "text-rose"}>
                {latestTurn.sla_passed
                  ? `Passes ${latestTurn.sla_target_ms}ms SLA`
                  : `Breaches ${latestTurn.sla_target_ms}ms SLA`}
              </span>
            ) : (
              <span>Ready for live turn</span>
            )}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Activity size={14} />
            <span>Benchmark P50 / P90</span>
          </div>
          <div className="kpi-value mono">
            {benchmark
              ? `${benchmark.percentiles.p50_ms} / ${benchmark.percentiles.p90_ms} ms`
              : "—"}
          </div>
          <div className="kpi-sub">
            {benchmark
              ? `${benchmark.sla_500ms_pass_rate}% under 500ms SLA`
              : "25-turn Monte Carlo ready"}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Zap size={14} />
            <span>Barge-In Guard</span>
          </div>
          <div className="kpi-value mono">
            {pipeline.enable_barge_in_guard ? "Dual-VAD Active" : "Echo Guard Off"}
          </div>
          <div className="kpi-sub">
            {benchmark
              ? `${benchmark.barge_in_recovery_rate}% interruption recovery`
              : "Instant TTS abort ready"}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Cpu size={14} />
            <span>Est. Cost / 1k Call Min</span>
          </div>
          <div className="kpi-value mono">${(estCostPerMin * 1000).toFixed(2)}</div>
          <div className="kpi-sub mono">${estCostPerMin.toFixed(4)} / active min</div>
        </div>
      </section>

      {errorMsg && (
        <div className="error-banner" role="alert">
          <AlertTriangle size={16} />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* TAB 1: LIVE VOICE & DIALOGUE SIMULATOR */}
      {activeTab === "simulator" && (
        <main className="simulator-grid">
          {/* Left Panel: Persona & Pipeline Configurator */}
          <aside className="panel config-panel">
            <div className="panel-header">
              <h2>
                <Sparkles size={16} />
                <span>Agent Persona</span>
              </h2>
              <span className="pill pill-slate">3 Presets</span>
            </div>

            <div className="persona-list">
              {(presets?.personas ?? []).map((persona) => {
                const isSelected = persona.id === selectedPersonaId;
                return (
                  <button
                    key={persona.id}
                    type="button"
                    className={`persona-card ${isSelected ? "selected" : ""}`}
                    onClick={() => handleSelectPersona(persona.id)}
                  >
                    <div className="persona-card-top">
                      <span className="persona-name">{persona.name}</span>
                      {isSelected && <span className="active-dot" />}
                    </div>
                    <span className="persona-channel mono">{persona.channel}</span>
                    <p className="persona-desc">{persona.description}</p>
                  </button>
                );
              })}
            </div>

            <div className="divider" />

            <div className="panel-header">
              <h2>
                <Cpu size={16} />
                <span>Streaming Stack</span>
              </h2>
              <span className="mono text-muted">{pipeline.webrtc_region}</span>
            </div>

            <div className="config-fields">
              <label className="field-group">
                <span>VAD / Endpointing</span>
                <select
                  value={pipeline.vad_id}
                  onChange={(e) => setPipeline((p) => ({ ...p, vad_id: e.target.value }))}
                >
                  {(presets?.vad_providers ?? []).map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name} (~{v.mean_ms}ms)
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-group">
                <span>Streaming ASR</span>
                <select
                  value={pipeline.asr_id}
                  onChange={(e) => setPipeline((p) => ({ ...p, asr_id: e.target.value }))}
                >
                  {(presets?.asr_providers ?? []).map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name} (~{a.mean_ms}ms)
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-group">
                <span>Dialogue LLM</span>
                <select
                  value={pipeline.llm_id}
                  onChange={(e) => setPipeline((p) => ({ ...p, llm_id: e.target.value }))}
                >
                  {(presets?.llm_providers ?? []).map((l) => (
                    <option key={l.id} value={l.id}>
                      {l.name} (~{l.mean_ms}ms)
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-group">
                <span>Streaming TTS</span>
                <select
                  value={pipeline.tts_id}
                  onChange={(e) => setPipeline((p) => ({ ...p, tts_id: e.target.value }))}
                >
                  {(presets?.tts_providers ?? []).map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.name} (~{t.mean_ms}ms)
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-group">
                <span>WebRTC Edge PoP</span>
                <select
                  value={pipeline.webrtc_region}
                  onChange={(e) =>
                    setPipeline((p) => ({ ...p, webrtc_region: e.target.value as RegionType }))
                  }
                >
                  {(presets?.regions ?? []).map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.label} (+{r.mean_jitter_ms}ms)
                    </option>
                  ))}
                </select>
              </label>

              <div className="field-group">
                <span>Real-Time Voice SLA Target</span>
                <div className="sla-pills">
                  {[400, 500, 700].map((target) => (
                    <button
                      key={target}
                      type="button"
                      className={`mini-pill ${pipeline.sla_target_ms === target ? "active" : ""}`}
                      onClick={() => setPipeline((p) => ({ ...p, sla_target_ms: target }))}
                    >
                      {target}ms
                    </button>
                  ))}
                </div>
              </div>

              <label className="toggle-row">
                <div>
                  <span className="toggle-title">Barge-In Interruption Guard</span>
                  <span className="toggle-sub">Dual-VAD + instant TTS stream abort</span>
                </div>
                <input
                  type="checkbox"
                  checked={pipeline.enable_barge_in_guard}
                  onChange={(e) =>
                    setPipeline((p) => ({ ...p, enable_barge_in_guard: e.target.checked }))
                  }
                />
              </label>
            </div>
          </aside>

          {/* Center Panel: Live Voice Console & Transcript */}
          <section className="panel console-panel">
            <div className="panel-header">
              <div className="console-title-wrap">
                <h2>
                  <AudioLines size={16} />
                  <span>{activePersona?.name ?? "Voice Agent Console"}</span>
                </h2>
                <span className="pill pill-emerald mono">
                  State: {formatStateLabel(currentState)}
                </span>
              </div>
              <div className="console-controls">
                <button
                  type="button"
                  className={`icon-btn ${ttsPlaybackEnabled ? "active-cyan" : ""}`}
                  onClick={() => setTtsPlaybackEnabled((v) => !v)}
                  title="Toggle Browser Speech Synthesis Playback"
                >
                  {ttsPlaybackEnabled ? <Volume2 size={15} /> : <VolumeX size={15} />}
                  <span>{ttsPlaybackEnabled ? "Voice On" : "Voice Off"}</span>
                </button>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={handleResetPersonaSession}
                  title="Reset Conversation Session"
                >
                  <RotateCcw size={15} />
                  <span>Reset</span>
                </button>
              </div>
            </div>

            {/* Live WebRTC Waveform Banner */}
            <div className={`waveform-strip ${isSimulating || isListening ? "active" : ""}`}>
              <div className="waveform-meta">
                <span className="live-indicator" />
                <span className="mono">
                  {isListening
                    ? "MIC STREAMING · WEB SPEECH API"
                    : isSimulating
                    ? "STREAMING ASR → LLM → TTS..."
                    : `FULL-DUPLEX WEBRTC · ${activeRegion?.label ?? "US-EAST"}`}
                </span>
              </div>
              <div className="waveform-bars" aria-hidden="true">
                {Array.from({ length: 18 }).map((_, idx) => (
                  <span
                    key={idx}
                    className="wave-bar"
                    style={{ animationDelay: `${(idx % 6) * 0.11}s` }}
                  />
                ))}
              </div>
            </div>

            {/* Scrollable Conversation Transcript */}
            <div className="transcript-feed" ref={transcriptFeedRef} aria-live="polite">
              {activePersona && (
                <article className="transcript-bubble bubble-agent">
                  <div className="bubble-header">
                    <span className="speaker-tag">
                      <Bot size={13} />
                      <span>Agent Opening</span>
                    </span>
                    <span className="mono text-muted">Initial Prompt</span>
                  </div>
                  <p>{activePersona.opening_line}</p>
                </article>
              )}

              {personaTurns.map((turn) => (
                <React.Fragment key={turn.turn_id}>
                  <article className="transcript-bubble bubble-user">
                    <div className="bubble-header">
                      <span className="speaker-tag">
                        <User size={13} />
                        <span>Caller · Turn #{turn.turn_index}</span>
                      </span>
                      <div className="bubble-badges">
                        {turn.barge_in.triggered && (
                          <span className="pill pill-amber">Barge-In Interruption</span>
                        )}
                        <span className="mono text-muted">ASR {turn.asr_confidence}%</span>
                      </div>
                    </div>
                    <p>{turn.user_transcript}</p>
                  </article>

                  <article className="transcript-bubble bubble-agent">
                    <div className="bubble-header">
                      <span className="speaker-tag">
                        <Bot size={13} />
                        <span>VoiceFlow Agent</span>
                      </span>
                      <div className="bubble-badges">
                        <span
                          className={`pill mono ${turn.sla_passed ? "pill-emerald" : "pill-rose"}`}
                        >
                          {turn.total_v2v_ms.toFixed(1)}ms V2V
                        </span>
                        {!turn.guardrail.passed && (
                          <span className="pill pill-rose">Guardrail Triggered</span>
                        )}
                      </div>
                    </div>
                    <p>{turn.agent_response}</p>
                    <div className="bubble-footer mono">
                      <span>Intent: {turn.intent}</span>
                      <span>
                        {formatStateLabel(turn.previous_state)} → {formatStateLabel(turn.next_state)}
                      </span>
                    </div>
                  </article>
                </React.Fragment>
              ))}
            </div>

            {/* One-Click Sample Utterance Chips */}
            {activePersona && (
              <div className="sample-section">
                <span className="sample-label">One-click caller utterances:</span>
                <div className="sample-chips">
                  {activePersona.sample_utterances.map((sample) => (
                    <button
                      key={sample.label}
                      type="button"
                      className={`chip-btn ${sample.barge_in_suggested ? "chip-barge" : ""}`}
                      disabled={isSimulating}
                      onClick={() => void handleRunTurn(sample.text, sample.barge_in_suggested)}
                    >
                      {sample.barge_in_suggested && <Zap size={12} />}
                      <span>{sample.label}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Composer */}
            <form
              className="composer"
              onSubmit={(e) => {
                e.preventDefault();
                void handleRunTurn();
              }}
            >
              <div className="composer-input-row">
                <button
                  type="button"
                  className={`mic-btn ${isListening ? "listening" : ""}`}
                  onClick={toggleMicrophone}
                  title="Dictate via Web Speech API"
                >
                  {isListening ? <MicOff size={16} /> : <Mic size={16} />}
                </button>
                <input
                  type="text"
                  value={utteranceInput}
                  onChange={(e) => setUtteranceInput(e.target.value)}
                  placeholder="Type a caller utterance or click a sample chip above..."
                  aria-label="Caller utterance"
                />
              </div>

              {speechNotice && <div className="speech-notice">{speechNotice}</div>}

              <div className="composer-actions">
                <button
                  type="button"
                  className="btn-barge"
                  disabled={isSimulating}
                  onClick={() =>
                    void handleRunTurn(
                      utteranceInput.trim() ||
                        activePersona?.sample_utterances.find((s) => s.barge_in_suggested)?.text ||
                        "Hold on — wait a second, can we jump straight to pricing and timeline?",
                      true
                    )
                  }
                >
                  <Zap size={15} />
                  <span>Simulate Barge-In</span>
                </button>
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={isSimulating || !utteranceInput.trim()}
                >
                  <Send size={15} />
                  <span>{isSimulating ? "Streaming..." : "Send Turn"}</span>
                </button>
              </div>
            </form>
          </section>

          {/* Right Panel: Latency Waterfall & State Inspector */}
          <aside className="panel inspector-panel">
            <div className="panel-header">
              <h2>
                <Gauge size={16} />
                <span>Latency Waterfall</span>
              </h2>
              {latestTurn && (
                <span
                  className={`pill mono ${latestTurn.sla_passed ? "pill-emerald" : "pill-rose"}`}
                >
                  {latestTurn.total_v2v_ms.toFixed(1)}ms / {latestTurn.sla_target_ms}ms
                </span>
              )}
            </div>

            {latestTurn ? (
              <div className="waterfall-list">
                {latestTurn.latency_breakdown.map((stage) => {
                  const widthPct = Math.min(
                    100,
                    Math.max(6, (stage.ms / Math.max(latestTurn.total_v2v_ms, 500)) * 100)
                  );
                  return (
                    <div key={stage.stage} className="waterfall-row">
                      <div className="waterfall-row-top">
                        <div>
                          <span className="stage-name">{stage.stage}</span>
                          <span className="stage-provider">{stage.provider}</span>
                        </div>
                        <span className={`mono stage-ms status-${stage.status}`}>
                          {stage.ms.toFixed(1)}ms ({stage.share_pct}%)
                        </span>
                      </div>
                      <div className="waterfall-track">
                        <div
                          className={`waterfall-fill ${getStageColorClass(stage.stage)}`}
                          style={{ width: `${widthPct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}

                {/* Total Stacked V2V Bar */}
                <div className="total-v2v-box">
                  <div className="waterfall-row-top">
                    <span className="stage-name">Total Voice-to-Voice</span>
                    <span
                      className={`mono total-ms ${
                        latestTurn.sla_passed ? "text-emerald" : "text-rose"
                      }`}
                    >
                      {latestTurn.total_v2v_ms.toFixed(1)} ms
                    </span>
                  </div>
                  <div className="stacked-bar-track">
                    {latestTurn.latency_breakdown.map((stage) => (
                      <div
                        key={stage.stage}
                        className={`stacked-segment ${getStageColorClass(stage.stage)}`}
                        style={{ width: `${stage.share_pct}%` }}
                        title={`${stage.stage}: ${stage.ms}ms`}
                      />
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <p className="empty-hint">
                Send a turn or click a sample utterance to inspect live ASR→LLM→TTS latency.
              </p>
            )}

            {/* Barge-In Recovery Telemetry */}
            <div className="subcard">
              <div className="subcard-header">
                <span className="subcard-title">
                  <Zap size={14} />
                  <span>Barge-In Recovery</span>
                </span>
                <span
                  className={`pill ${
                    latestTurn?.barge_in.triggered
                      ? latestTurn.barge_in.recovered
                        ? "pill-amber"
                        : "pill-rose"
                      : "pill-slate"
                  }`}
                >
                  {latestTurn?.barge_in.triggered
                    ? latestTurn.barge_in.recovered
                      ? "Recovered"
                      : "Overlap Leak"
                    : "Standby"}
                </span>
              </div>
              {latestTurn?.barge_in.triggered ? (
                <div className="barge-metrics mono">
                  <div>
                    <span>VAD Detect</span>
                    <strong>{latestTurn.barge_in.detection_ms}ms</strong>
                  </div>
                  <div>
                    <span>TTS Cancel</span>
                    <strong>{latestTurn.barge_in.tts_cancel_ms}ms</strong>
                  </div>
                  <div>
                    <span>Ring Flush</span>
                    <strong>{latestTurn.barge_in.audio_buffer_flushed_ms}ms</strong>
                  </div>
                </div>
              ) : (
                <p className="subcard-note">
                  Click <strong>Simulate Barge-In</strong> to measure VAD interrupt detection, TTS
                  stream abort, and WebRTC ring-buffer flush latency.
                </p>
              )}
            </div>

            {/* Dialogue State Machine Progress */}
            <div className="subcard">
              <div className="subcard-header">
                <span className="subcard-title">
                  <Activity size={14} />
                  <span>Dialogue State Machine</span>
                </span>
                <span className="mono text-cyan">
                  {latestTurn ? `${latestTurn.state_progress_pct}%` : "20%"}
                </span>
              </div>
              <div className="state-stepper">
                {(activePersona?.states ?? []).map((stateName, idx) => {
                  const activeIdx = (activePersona?.states ?? []).indexOf(currentState);
                  const stepClass =
                    idx < activeIdx ? "done" : idx === activeIdx ? "current" : "upcoming";
                  return (
                    <div key={stateName} className={`state-pill ${stepClass}`}>
                      {formatStateLabel(stateName)}
                    </div>
                  );
                })}
              </div>
              {latestTurn && (
                <div className="next-action-row mono">
                  <span>Next Action:</span>
                  <strong>{latestTurn.next_action}</strong>
                </div>
              )}
            </div>

            {/* Structured Slot Extraction & Guardrail */}
            <div className="subcard">
              <div className="subcard-header">
                <span className="subcard-title">
                  <ShieldCheck size={14} />
                  <span>Extracted Slots &amp; Guardrails</span>
                </span>
                <span
                  className={`pill ${
                    latestTurn?.guardrail.passed === false ? "pill-rose" : "pill-emerald"
                  }`}
                >
                  {latestTurn?.guardrail.passed === false ? "Escalated" : "Safe"}
                </span>
              </div>

              <pre className="json-box mono">
                {JSON.stringify(knownSlots, null, 2)}
              </pre>

              {activePersona && (
                <div className="missing-slots-wrap">
                  <span className="missing-label">Remaining required slots:</span>
                  <div className="slot-badges">
                    {activePersona.required_slots
                      .filter((slot) => !(slot in knownSlots))
                      .map((slot) => (
                        <span key={slot} className="pill pill-slate mono">
                          {slot}
                        </span>
                      ))}
                    {activePersona.required_slots.every((slot) => slot in knownSlots) && (
                      <span className="pill pill-emerald">All Slots Captured</span>
                    )}
                  </div>
                </div>
              )}

              {latestTurn && latestTurn.guardrail.flags.length > 0 && (
                <div className="slot-badges" style={{ marginTop: "8px" }}>
                  {latestTurn.guardrail.flags.map((flag) => (
                    <span key={flag} className="pill pill-rose mono">
                      {flag}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </aside>
        </main>
      )}

      {/* TAB 2: LATENCY BUDGET & P50/P90/P99 SLA ANALYZER */}
      {activeTab === "benchmark" && (
        <main className="benchmark-layout">
          <section className="panel benchmark-controls-panel">
            <div className="panel-header">
              <div>
                <h2>
                  <BarChart3 size={16} />
                  <span>Streaming SLA Stress Benchmarker</span>
                </h2>
                <p className="panel-subtitle">
                  Monte Carlo simulation of multi-turn voice sessions with tail-latency spikes,
                  WebRTC jitter, and barge-in interruption recovery.
                </p>
              </div>
              <button
                type="button"
                className="btn-primary"
                disabled={isBenchmarking}
                onClick={() => void handleRunBenchmark()}
              >
                <Play size={15} />
                <span>
                  {isBenchmarking
                    ? "Running Simulation..."
                    : `Run ${benchTurns}-Turn SLA Benchmark`}
                </span>
              </button>
            </div>

            <div className="benchmark-toolbar">
              <div className="quick-presets-group">
                <span className="toolbar-label">Compare Stack Presets:</span>
                <div className="sample-chips">
                  {QUICK_STACK_PRESETS.map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      className="chip-btn"
                      onClick={() => handleApplyQuickPreset(preset.config)}
                    >
                      <span>{preset.label}</span>
                      <span className="mono text-cyan">({preset.badge})</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="bench-params">
                <label className="inline-field">
                  <span>Turns</span>
                  <select
                    value={benchTurns}
                    onChange={(e) => setBenchTurns(Number(e.target.value))}
                  >
                    <option value={25}>25 turns</option>
                    <option value={50}>50 turns</option>
                    <option value={100}>100 turns</option>
                  </select>
                </label>

                <label className="inline-field">
                  <span>Barge-In Rate</span>
                  <select
                    value={benchBargeRate}
                    onChange={(e) => setBenchBargeRate(Number(e.target.value))}
                  >
                    <option value={0.12}>12% (Calm)</option>
                    <option value={0.24}>24% (Typical)</option>
                    <option value={0.45}>45% (Interrupt-Heavy)</option>
                  </select>
                </label>
              </div>
            </div>
          </section>

          {benchmark && (
            <>
              {/* Percentile & SLA Cards */}
              <section className="bench-kpi-grid">
                <div className="kpi-card">
                  <span className="kpi-label">P50 Median V2V</span>
                  <div className="kpi-value mono text-emerald">
                    {benchmark.percentiles.p50_ms} ms
                  </div>
                  <span className="kpi-sub mono">Mean {benchmark.percentiles.mean_ms}ms</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">P75 / P90 Tail</span>
                  <div className="kpi-value mono text-cyan">
                    {benchmark.percentiles.p75_ms} / {benchmark.percentiles.p90_ms} ms
                  </div>
                  <span className="kpi-sub mono">P99: {benchmark.percentiles.p99_ms}ms</span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">&lt;500ms / &lt;700ms SLA Pass</span>
                  <div className="kpi-value mono">
                    {benchmark.sla_500ms_pass_rate}% / {benchmark.sla_700ms_pass_rate}%
                  </div>
                  <span className="kpi-sub">
                    Target {benchmark.custom_sla_target_ms}ms: {benchmark.custom_sla_pass_rate}%
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Cost / 1,000 Call Min</span>
                  <div className="kpi-value mono">${benchmark.cost_per_1000_min_usd.toFixed(2)}</div>
                  <span className="kpi-sub mono">
                    Barge-in recovery {benchmark.barge_in_recovery_rate}% ({benchmark.barge_in_events}{" "}
                    events)
                  </span>
                </div>
              </section>

              {/* Charts Row */}
              <section className="bench-charts-grid">
                <div className="panel">
                  <div className="panel-header">
                    <h2>Percentile Latency vs 500ms / 700ms SLA</h2>
                    <span className="mono text-muted">
                      Min {benchmark.percentiles.min_ms}ms · Max {benchmark.percentiles.max_ms}ms
                    </span>
                  </div>

                  <div className="percentile-bars">
                    {[
                      { label: "P50 (Median)", val: benchmark.percentiles.p50_ms },
                      { label: "P75", val: benchmark.percentiles.p75_ms },
                      { label: "P90 (Production SLA)", val: benchmark.percentiles.p90_ms },
                      { label: "P99 (Worst Tail)", val: benchmark.percentiles.p99_ms },
                    ].map((row) => {
                      const scaleMax = Math.max(900, benchmark.percentiles.p99_ms * 1.12);
                      const pct = Math.min(100, (row.val / scaleMax) * 100);
                      const sla500Pos = (500 / scaleMax) * 100;
                      const sla700Pos = (700 / scaleMax) * 100;
                      const barClass =
                        row.val <= 500
                          ? "fill-emerald"
                          : row.val <= 700
                          ? "fill-amber"
                          : "fill-rose";

                      return (
                        <div key={row.label} className="pct-row">
                          <div className="pct-row-top">
                            <span>{row.label}</span>
                            <strong className="mono">{row.val.toFixed(1)} ms</strong>
                          </div>
                          <div className="pct-track">
                            <div
                              className="sla-marker marker-500"
                              style={{ left: `${sla500Pos}%` }}
                              title="500ms Real-Time Voice SLA"
                            />
                            <div
                              className="sla-marker marker-700"
                              style={{ left: `${sla700Pos}%` }}
                              title="700ms Conversational Threshold"
                            />
                            <div className={`pct-fill ${barClass}`} style={{ width: `${pct}%` }} />
                          </div>
                        </div>
                      );
                    })}
                    <div className="sla-legend mono">
                      <span className="legend-item">
                        <i className="dot-emerald" /> &le;500ms Optimal
                      </span>
                      <span className="legend-item">
                        <i className="dot-amber" /> 500–700ms Borderline
                      </span>
                      <span className="legend-item">
                        <i className="dot-rose" /> &gt;700ms Laggy
                      </span>
                    </div>
                  </div>
                </div>

                <div className="panel">
                  <div className="panel-header">
                    <h2>{benchmark.turns_simulated}-Turn Streaming Latency Timeline</h2>
                    <span className="pill pill-cyan mono">
                      Avg Cancel {benchmark.avg_barge_in_cancel_ms}ms
                    </span>
                  </div>

                  <div className="sparkbar-chart" role="img" aria-label="Turn latency timeline">
                    {benchmark.turn_latencies_ms.map((ms, idx) => {
                      const maxVal = Math.max(800, benchmark.percentiles.max_ms);
                      const heightPct = Math.max(12, Math.round((ms / maxVal) * 100));
                      const cls =
                        ms <= 500 ? "spark-emerald" : ms <= 700 ? "spark-amber" : "spark-rose";
                      return (
                        <div
                          key={idx}
                          className="spark-col"
                          title={`Turn ${idx + 1}: ${ms}ms`}
                        >
                          <div className={`spark-bar ${cls}`} style={{ height: `${heightPct}%` }} />
                        </div>
                      );
                    })}
                  </div>

                  <div className="recommendation-box">
                    <CheckCircle2 size={16} className="text-emerald" />
                    <p>{benchmark.recommendation}</p>
                  </div>
                </div>
              </section>

              {/* Stage Averages Table */}
              <section className="panel">
                <div className="panel-header">
                  <h2>Per-Stage Latency Budget Breakdown</h2>
                  <span className="mono text-muted">
                    {benchmark.pipeline_summary.vad} → {benchmark.pipeline_summary.asr} →{" "}
                    {benchmark.pipeline_summary.llm} → {benchmark.pipeline_summary.tts}
                  </span>
                </div>
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Pipeline Stage</th>
                        <th>Active Provider</th>
                        <th>Mean Latency</th>
                        <th>P90 Tail</th>
                        <th>Budget Share</th>
                      </tr>
                    </thead>
                    <tbody>
                      {benchmark.stage_averages.map((stage) => (
                        <tr key={stage.stage}>
                          <td>
                            <strong>{stage.stage}</strong>
                          </td>
                          <td>{stage.provider}</td>
                          <td className="mono">{stage.mean_ms.toFixed(1)} ms</td>
                          <td className="mono">{stage.p90_ms.toFixed(1)} ms</td>
                          <td className="mono">{stage.share_pct}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </>
          )}
        </main>
      )}

      {/* TAB 3: ARCHITECTURE & TURN TELEMETRY LOG */}
      {activeTab === "telemetry" && (
        <main className="telemetry-layout">
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2>Streaming Voice Agent Architecture</h2>
                <p className="panel-subtitle">
                  End-to-end real-time WebRTC &amp; SIP audio pipeline wired to your currently
                  selected providers.
                </p>
              </div>
              <span className="pill pill-emerald mono">Full-Duplex Streaming</span>
            </div>

            <div className="arch-flow">
              {[
                {
                  step: "1. Audio Ingress",
                  provider: activeRegion?.label ?? "US-East Edge",
                  detail: `LiveKit WebRTC / SIP (+${activeRegion?.mean_jitter_ms ?? 24}ms jitter)`,
                },
                {
                  step: "2. VAD Endpointing",
                  provider: providerLookup.get(pipeline.vad_id)?.name ?? pipeline.vad_id,
                  detail: `~${providerLookup.get(pipeline.vad_id)?.mean_ms ?? 42}ms · Barge-in Guard ${
                    pipeline.enable_barge_in_guard ? "ON" : "OFF"
                  }`,
                },
                {
                  step: "3. Streaming ASR",
                  provider: providerLookup.get(pipeline.asr_id)?.name ?? pipeline.asr_id,
                  detail: `~${providerLookup.get(pipeline.asr_id)?.mean_ms ?? 104}ms TTFB`,
                },
                {
                  step: "4. Dialogue LLM",
                  provider: providerLookup.get(pipeline.llm_id)?.name ?? pipeline.llm_id,
                  detail: `~${providerLookup.get(pipeline.llm_id)?.mean_ms ?? 162}ms TTFT + Slots`,
                },
                {
                  step: "5. Streaming TTS",
                  provider: providerLookup.get(pipeline.tts_id)?.name ?? pipeline.tts_id,
                  detail: `~${providerLookup.get(pipeline.tts_id)?.mean_ms ?? 76}ms TTFB + Abort`,
                },
              ].map((node) => (
                <div key={node.step} className="arch-node">
                  <span className="arch-step mono">{node.step}</span>
                  <strong>{node.provider}</strong>
                  <span className="arch-detail mono">{node.detail}</span>
                </div>
              ))}
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <div>
                <h2>Per-Turn Telemetry &amp; Extracted Slot Log</h2>
                <p className="panel-subtitle">
                  Inspect latency SLA compliance, barge-in events, state transitions, and JSON slots
                  across every simulated turn.
                </p>
              </div>
              <div className="sample-chips">
                <button
                  type="button"
                  className={`mini-pill ${telemetryFilter === "all" ? "active" : ""}`}
                  onClick={() => setTelemetryFilter("all")}
                >
                  All ({turns.length})
                </button>
                <button
                  type="button"
                  className={`mini-pill ${telemetryFilter === "barge_in" ? "active" : ""}`}
                  onClick={() => setTelemetryFilter("barge_in")}
                >
                  Barge-In ({turns.filter((t) => t.barge_in.triggered).length})
                </button>
                <button
                  type="button"
                  className={`mini-pill ${telemetryFilter === "sla_breach" ? "active" : ""}`}
                  onClick={() => setTelemetryFilter("sla_breach")}
                >
                  SLA Breach ({turns.filter((t) => !t.sla_passed).length})
                </button>
              </div>
            </div>

            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Turn</th>
                    <th>Persona</th>
                    <th>Intent &amp; State</th>
                    <th>Total V2V</th>
                    <th>SLA</th>
                    <th>Barge-In</th>
                    <th>Extracted JSON Slots</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredTelemetry.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="empty-table-cell">
                        No matching turns recorded yet. Run turns in the Live Voice Studio!
                      </td>
                    </tr>
                  ) : (
                    filteredTelemetry.map((turn) => (
                      <tr key={turn.turn_id}>
                        <td className="mono">#{turn.turn_index}</td>
                        <td>{turn.persona_id}</td>
                        <td>
                          <div className="mono">{turn.intent}</div>
                          <div className="table-sub">
                            {formatStateLabel(turn.previous_state)} →{" "}
                            {formatStateLabel(turn.next_state)}
                          </div>
                        </td>
                        <td className="mono">
                          <strong>{turn.total_v2v_ms.toFixed(1)} ms</strong>
                        </td>
                        <td>
                          <span
                            className={`pill ${turn.sla_passed ? "pill-emerald" : "pill-rose"}`}
                          >
                            {turn.sla_passed ? "PASS" : "BREACH"}
                          </span>
                        </td>
                        <td>
                          {turn.barge_in.triggered ? (
                            <span className="pill pill-amber mono">
                              {turn.barge_in.tts_cancel_ms}ms abort
                            </span>
                          ) : (
                            <span className="text-muted">—</span>
                          )}
                        </td>
                        <td>
                          <code className="slot-inline-code mono">
                            {Object.keys(turn.extracted_slots).length > 0
                              ? JSON.stringify(turn.extracted_slots)
                              : "{}"}
                          </code>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </main>
      )}
    </div>
  );
}
