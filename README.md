# VoiceFlow AI — Real-Time Voice Agent & Streaming Telemetry Studio

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + TypeScript](https://img.shields.io/badge/React%2018-TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Vercel Deploy](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel&logoColor=white)](https://voice-agent-workbench-app.vercel.app)

**VoiceFlow AI** is a full-stack real-time Voice AI engineering workbench and streaming telemetry studio designed for modeling, stress-testing, and optimizing production **LiveKit WebRTC / SIP + ASR → LLM → TTS** conversational voice pipelines.

---

## Core Capabilities

### 1. Live Voice & Dialogue Simulator
- **3 Production Voice Agent Personas**:
  - **Outbound Lead Qualification Agent** (*LiveKit SIP / Amazon Connect* — BANT slot extraction, pricing objection handling, demo booking)
  - **AI Technical Screening Recruiter** (*LiveKit WebRTC Browser* — stack probing, distributed systems latency evaluation, compensation alignment)
  - **Healthcare Appointment Concierge** (*Amazon Connect HIPAA Voice* — identity verification, insurance checks, 911 emergency red-flag escalation & SSN/payment PII redaction)
- **Swappable Real-Time Streaming Stack**:
  - **VAD / Endpointing**: `Silero VAD v5`, `WebRTC VAD`, `Semantic Turn Detector`
  - **Streaming ASR**: `Deepgram Nova-3`, `Whisper Large-v3-Turbo`, `AssemblyAI Universal-2`
  - **Dialogue LLM**: `Gemini 2.5 Flash`, `GPT-4o-mini`, `Llama-3.3-70B vLLM`
  - **Streaming TTS**: `ElevenLabs Flash v2.5`, `Cartesia Sonic-2`, `Deepgram Aura-2`
  - **WebRTC Edge PoPs**: `US-East`, `EU-West`, `AP-South`
- **Voice Interaction & Barge-In Testing**:
  - Browser Web Speech API dictation + optional Speech Synthesis audio playback
  - One-click **Simulate Barge-In** interruption telemetry measuring VAD detection ms, TTS stream abort ms, and WebRTC audio ring-buffer flush ms
  - Live stage-by-stage **Latency Waterfall** (`VAD`, `ASR TTFB`, `LLM TTFT`, `TTS TTFB`, `WebRTC Jitter`, `Total V2V ms`) + **Dialogue State Machine** progression + **Structured JSON Slot Extraction**

### 2. Latency Budget & P50 / P75 / P90 / P99 SLA Analyzer
- Runs a configurable **25–100 turn Monte Carlo streaming session benchmark** with realistic tail-latency spikes and interruption rates.
- Evaluates compliance against **500ms** and **700ms** real-time conversational voice SLAs, calculates **Barge-In Recovery Rate**, estimates **Cost per 1,000 Call Minutes**, and surfaces automated bottleneck optimization guidance.

### 3. Architecture & Per-Turn Telemetry Log
- Visualizes the full-duplex streaming architecture wired to the currently selected providers.
- Logs every turn with intent, state transitions, total V2V ms, SLA Pass/Breach badge, barge-in abort telemetry, and extracted JSON slots.

---

## API Reference

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/health` | `GET` | Service health and version check |
| `/api/presets` | `GET` | Personas, VAD/ASR/LLM/TTS component latency & cost profiles, WebRTC edge regions |
| `/api/simulate-turn` | `POST` | Runs a single streaming voice turn with latency waterfall, slot extraction, state transition, guardrails, and barge-in telemetry |
| `/api/stress-benchmark` | `POST` | Runs a multi-turn Monte Carlo streaming benchmark returning P50/P75/P90/P99 latency, SLA pass rates, barge-in recovery, and cost per 1,000 minutes |

---

## Local Development

### Backend (FastAPI)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r backend/requirements.txt
.venv/bin/uvicorn app.main:app --app-dir backend --reload --port 8000
```

### Frontend (React + TypeScript + Vite)
```bash
cd frontend
npm install
npm run dev
```

### Automated Verification
```bash
.venv/bin/pytest backend/tests -v
```

---

## Deployment Architecture (Vercel)
- `frontend/` compiles via Vite into `frontend/dist/`.
- `api/index.py` mounts the FastAPI backend and serves the built React SPA via `StaticFiles(html=True)`.
- `vercel.json` bundles `frontend/dist/**` with the Python serverless entrypoint for single-origin `/api/*` and SPA delivery.
