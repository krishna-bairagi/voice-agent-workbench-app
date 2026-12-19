"""FastAPI entrypoint for VoiceFlow AI — Real-Time Voice Agent & Streaming Telemetry Studio."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    PresetsResponse,
    SimulateTurnRequest,
    SimulateTurnResponse,
    StressBenchmarkRequest,
    StressBenchmarkResponse,
)
from .pipeline import get_presets, run_stress_benchmark, simulate_turn

app = FastAPI(
    title="VoiceFlow AI — Real-Time Voice Agent & Streaming Telemetry Studio",
    version="1.0.0",
    description=(
        "Full-stack Voice AI workbench simulating LiveKit WebRTC, Silero VAD, "
        "Deepgram/Whisper ASR, Gemini/vLLM Dialogue State, ElevenLabs/Cartesia TTS, "
        "barge-in recovery, and P50/P90/P99 real-time SLA benchmarks."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "voiceflow-ai-workbench",
        "version": "1.0.0",
    }


@app.get("/api/presets", response_model=PresetsResponse)
def list_presets() -> PresetsResponse:
    return get_presets()


@app.post("/api/simulate-turn", response_model=SimulateTurnResponse)
def post_simulate_turn(payload: SimulateTurnRequest) -> SimulateTurnResponse:
    try:
        return simulate_turn(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/stress-benchmark", response_model=StressBenchmarkResponse)
def post_stress_benchmark(payload: StressBenchmarkRequest) -> StressBenchmarkResponse:
    try:
        return run_stress_benchmark(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
