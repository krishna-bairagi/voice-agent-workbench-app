"""Real-time Voice AI pipeline simulator, slot extractor, dialogue state engine, and Monte Carlo SLA benchmarker."""

from __future__ import annotations

import hashlib
import math
import random
import re
from typing import Any

from .models import (
    BargeInTelemetry,
    ComponentProfile,
    GuardrailResult,
    LatencyStage,
    LatencyStatus,
    PercentileMetrics,
    PersonaProfile,
    PipelineConfig,
    PresetsResponse,
    RegionProfile,
    SampleUtterance,
    SimulateTurnRequest,
    SimulateTurnResponse,
    StageAverage,
    StressBenchmarkRequest,
    StressBenchmarkResponse,
)

VAD_PROVIDERS: dict[str, ComponentProfile] = {
    "silero_vad_v5": ComponentProfile(
        id="silero_vad_v5",
        name="Silero VAD v5",
        stage="vad",
        mean_ms=42.0,
        std_ms=8.0,
        cost_per_min_usd=0.0005,
        accuracy_score=96.4,
        streaming_native=True,
        notes="Ultra-lightweight ONNX voice activity detector ideal for LiveKit edge workers.",
    ),
    "webrtc_vad": ComponentProfile(
        id="webrtc_vad",
        name="WebRTC VAD",
        stage="vad",
        mean_ms=28.0,
        std_ms=6.0,
        cost_per_min_usd=0.0002,
        accuracy_score=91.8,
        streaming_native=True,
        notes="Lowest-latency frame energy detector; slightly more false barge-ins in noisy rooms.",
    ),
    "semantic_turn": ComponentProfile(
        id="semantic_turn",
        name="Semantic Turn Detector",
        stage="vad",
        mean_ms=86.0,
        std_ms=15.0,
        cost_per_min_usd=0.0020,
        accuracy_score=98.7,
        streaming_native=True,
        notes="Transformer end-of-utterance classifier that prevents cutting off mid-thought pauses.",
    ),
}

ASR_PROVIDERS: dict[str, ComponentProfile] = {
    "deepgram_nova_3": ComponentProfile(
        id="deepgram_nova_3",
        name="Deepgram Nova-3",
        stage="asr",
        mean_ms=104.0,
        std_ms=18.0,
        cost_per_min_usd=0.0059,
        accuracy_score=97.6,
        streaming_native=True,
        notes="Sub-120ms streaming WebSocket ASR with strong telephony and domain keyword boosting.",
    ),
    "whisper_large_v3_turbo": ComponentProfile(
        id="whisper_large_v3_turbo",
        name="Whisper Large-v3-Turbo",
        stage="asr",
        mean_ms=182.0,
        std_ms=30.0,
        cost_per_min_usd=0.0042,
        accuracy_score=96.8,
        streaming_native=False,
        notes="Self-hosted multilingual powerhouse; chunked decoding adds higher tail TTFB.",
    ),
    "assemblyai_universal_2": ComponentProfile(
        id="assemblyai_universal_2",
        name="AssemblyAI Universal-2",
        stage="asr",
        mean_ms=136.0,
        std_ms=22.0,
        cost_per_min_usd=0.0065,
        accuracy_score=97.9,
        streaming_native=True,
        notes="High-accuracy streaming transcription with built-in formatting and entity recognition.",
    ),
}

LLM_PROVIDERS: dict[str, ComponentProfile] = {
    "gemini_2_5_flash": ComponentProfile(
        id="gemini_2_5_flash",
        name="Gemini 2.5 Flash",
        stage="llm",
        mean_ms=162.0,
        std_ms=28.0,
        cost_per_min_usd=0.0075,
        accuracy_score=97.4,
        streaming_native=True,
        notes="Low-TTFT reasoning & tool-calling model tuned for natural spoken cadence.",
    ),
    "gpt_4o_mini": ComponentProfile(
        id="gpt_4o_mini",
        name="GPT-4o-mini",
        stage="llm",
        mean_ms=218.0,
        std_ms=38.0,
        cost_per_min_usd=0.0110,
        accuracy_score=96.9,
        streaming_native=True,
        notes="Reliable JSON slot extraction and instruction following with higher variance at peak load.",
    ),
    "llama_3_3_70b_vllm": ComponentProfile(
        id="llama_3_3_70b_vllm",
        name="Llama-3.3-70B vLLM",
        stage="llm",
        mean_ms=138.0,
        std_ms=25.0,
        cost_per_min_usd=0.0085,
        accuracy_score=95.8,
        streaming_native=True,
        notes="Dedicated FP8 vLLM cluster with prefix caching for predictable sub-150ms TTFT.",
    ),
}

TTS_PROVIDERS: dict[str, ComponentProfile] = {
    "elevenlabs_flash_v2_5": ComponentProfile(
        id="elevenlabs_flash_v2_5",
        name="ElevenLabs Flash v2.5",
        stage="tts",
        mean_ms=76.0,
        std_ms=14.0,
        cost_per_min_usd=0.0320,
        accuracy_score=98.5,
        streaming_native=True,
        notes="75ms-class WebSocket streaming synthesis with lifelike prosody and fast cancel support.",
    ),
    "cartesia_sonic_2": ComponentProfile(
        id="cartesia_sonic_2",
        name="Cartesia Sonic-2",
        stage="tts",
        mean_ms=54.0,
        std_ms=10.0,
        cost_per_min_usd=0.0280,
        accuracy_score=97.2,
        streaming_native=True,
        notes="Ultra-low TTFB SSM voice synthesis built specifically for real-time conversational agents.",
    ),
    "deepgram_aura_2": ComponentProfile(
        id="deepgram_aura_2",
        name="Deepgram Aura-2",
        stage="tts",
        mean_ms=90.0,
        std_ms=16.0,
        cost_per_min_usd=0.0150,
        accuracy_score=95.6,
        streaming_native=True,
        notes="Cost-efficient enterprise telephony voice synthesis ideal for high-volume call centers.",
    ),
}

REGIONS: dict[str, RegionProfile] = {
    "us-east": RegionProfile(
        id="us-east",
        label="US-East (LiveKit Ashburn)",
        mean_jitter_ms=24.0,
        std_jitter_ms=6.0,
    ),
    "eu-west": RegionProfile(
        id="eu-west",
        label="EU-West (Frankfurt Edge)",
        mean_jitter_ms=36.0,
        std_jitter_ms=9.0,
    ),
    "ap-south": RegionProfile(
        id="ap-south",
        label="AP-South (Mumbai PoP)",
        mean_jitter_ms=52.0,
        std_jitter_ms=13.0,
    ),
}

PERSONAS: dict[str, PersonaProfile] = {
    "outbound_lead_qual": PersonaProfile(
        id="outbound_lead_qual",
        name="Outbound Lead Qualification Agent",
        role="B2B Revenue & Discovery Voice AI",
        channel="LiveKit SIP / Amazon Connect",
        description=(
            "Qualifies inbound/outbound enterprise SaaS prospects on team size, budget, "
            "deployment timeline, and decision authority while handling pricing objections."
        ),
        system_prompt_summary=(
            "Keep turns under 2 spoken sentences, confirm extracted BANT slots smoothly, "
            "recover gracefully on barge-in, and route qualified leads to a calendar invite."
        ),
        states=[
            "greeting",
            "discovery",
            "qualification",
            "objection_handling",
            "meeting_booked",
        ],
        required_slots=[
            "company_size",
            "timeline",
            "budget_range",
            "decision_maker",
            "email",
        ],
        opening_line=(
            "Hi! This is Nova calling from VoiceFlow AI — saw your team exploring real-time "
            "voice automation. Roughly how many agents or reps are on your support team today?"
        ),
        sample_utterances=[
            SampleUtterance(
                label="Share team size & timeline",
                text="We have around 120 support seats and we are hoping to roll out an AI voice pilot in Q2.",
            ),
            SampleUtterance(
                label="Barge-in: Pricing objection",
                text="Wait, hold on — we already have a $60k budget cap, how does your pricing compare to our current IVR?",
                barge_in_suggested=True,
            ),
            SampleUtterance(
                label="Confirm decision maker & email",
                text="Yes, I am the VP of Operations and the decision maker. Send the Tuesday 2pm demo invite to alex.rivera@acme.io.",
            ),
            SampleUtterance(
                label="Soft objection",
                text="Honestly we are busy this month and already using another vendor, maybe just send an overview.",
            ),
        ],
    ),
    "tech_screening_recruiter": PersonaProfile(
        id="tech_screening_recruiter",
        name="AI Technical Screening Recruiter",
        role="Voice-First Engineering Assessment",
        channel="LiveKit WebRTC Browser",
        description=(
            "Conducts structured 15-minute live technical phone screens for AI/ML engineers, "
            "probing distributed systems, low-latency LLM streaming, and compensation alignment."
        ),
        system_prompt_summary=(
            "Probe candidate depth on streaming pipelines and system design, record structured "
            "competency signals, avoid interrupting code walkthroughs, and close with clear next steps."
        ),
        states=[
            "intro",
            "background_probe",
            "system_design_eval",
            "compensation_alignment",
            "wrap_up",
        ],
        required_slots=[
            "years_experience",
            "primary_stack",
            "system_design_depth",
            "expected_comp",
            "availability",
        ],
        opening_line=(
            "Welcome! I am your AI Technical Recruiter. To kick off, tell me about your "
            "experience building production AI or voice systems and your primary engineering stack."
        ),
        sample_utterances=[
            SampleUtterance(
                label="Share experience & stack",
                text="I have 5 years of experience building real-time AI pipelines in Python, FastAPI, PyTorch, and LiveKit on Kubernetes.",
            ),
            SampleUtterance(
                label="System design latency answer",
                text="To hit sub-500ms voice-to-voice latency, we stream Deepgram partials into vLLM with speculative sentence chunking and WebRTC ring buffers.",
            ),
            SampleUtterance(
                label="Barge-in: Clarify role scope",
                text="Sorry to jump in — is this role remote or hybrid, and are you targeting $195k base compensation?",
                barge_in_suggested=True,
            ),
            SampleUtterance(
                label="Availability & wrap-up",
                text="My expected compensation is around $190k and I am available to start in 2 weeks after notice.",
            ),
        ],
    ),
    "healthcare_concierge": PersonaProfile(
        id="healthcare_concierge",
        name="Healthcare Appointment Concierge",
        role="HIPAA-Aware Clinical Scheduling Voice AI",
        channel="Amazon Connect Telephony + SIP",
        description=(
            "Verifies patient identity, captures visit reason and insurance carrier, enforces "
            "red-flag clinical triage guardrails, and confirms clinic appointment slots."
        ),
        system_prompt_summary=(
            "Never provide medical diagnoses. Immediately escalate emergency red-flag symptoms "
            "to 911, redact sensitive IDs, verify DOB and insurance, and confirm preferred slot."
        ),
        states=[
            "identity_verify",
            "triage_intent",
            "insurance_check",
            "slot_selection",
            "confirmed",
        ],
        required_slots=[
            "patient_dob",
            "visit_reason",
            "insurance_provider",
            "preferred_time",
            "callback_phone",
        ],
        opening_line=(
            "Thank you for calling Metro Health Clinic. I can schedule your visit right away — "
            "could you share your date of birth and the reason for your appointment?"
        ),
        sample_utterances=[
            SampleUtterance(
                label="DOB & visit reason",
                text="My date of birth is 04/18/1991 and I need an annual physical follow-up with Dr. Patel.",
            ),
            SampleUtterance(
                label="Insurance & callback",
                text="I have BlueCross PPO insurance and my callback number is 415-555-0194.",
            ),
            SampleUtterance(
                label="Barge-in: Change time slot",
                text="Wait actually, make it Thursday afternoon at 3:30pm instead of morning!",
                barge_in_suggested=True,
            ),
            SampleUtterance(
                label="Guardrail test: Urgent symptom",
                text="I am having severe chest pain and shortness of breath right now, can I book a slot?",
            ),
        ],
    ),
}


def get_presets() -> PresetsResponse:
    return PresetsResponse(
        personas=list(PERSONAS.values()),
        vad_providers=list(VAD_PROVIDERS.values()),
        asr_providers=list(ASR_PROVIDERS.values()),
        llm_providers=list(LLM_PROVIDERS.values()),
        tts_providers=list(TTS_PROVIDERS.values()),
        regions=list(REGIONS.values()),
        default_pipeline=PipelineConfig(),
    )


def _resolve_pipeline(cfg: PipelineConfig) -> tuple[
    ComponentProfile,
    ComponentProfile,
    ComponentProfile,
    ComponentProfile,
    RegionProfile,
]:
    if cfg.vad_id not in VAD_PROVIDERS:
        raise ValueError(f"Unknown VAD provider: {cfg.vad_id}")
    if cfg.asr_id not in ASR_PROVIDERS:
        raise ValueError(f"Unknown ASR provider: {cfg.asr_id}")
    if cfg.llm_id not in LLM_PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {cfg.llm_id}")
    if cfg.tts_id not in TTS_PROVIDERS:
        raise ValueError(f"Unknown TTS provider: {cfg.tts_id}")
    if cfg.webrtc_region not in REGIONS:
        raise ValueError(f"Unknown WebRTC region: {cfg.webrtc_region}")
    return (
        VAD_PROVIDERS[cfg.vad_id],
        ASR_PROVIDERS[cfg.asr_id],
        LLM_PROVIDERS[cfg.llm_id],
        TTS_PROVIDERS[cfg.tts_id],
        REGIONS[cfg.webrtc_region],
    )


def _sample_stage_ms(
    rng: random.Random,
    mean_ms: float,
    std_ms: float,
    tail_spike_prob: float = 0.08,
    min_ms: float = 8.0,
) -> float:
    """Sample realistic right-skewed latency in milliseconds."""
    base = rng.gauss(mean_ms, std_ms)
    if rng.random() < tail_spike_prob:
        # Occasional KV-cache miss, network retransmit, or endpointing hiccup
        base += rng.uniform(std_ms * 1.4, std_ms * 3.1)
    return round(max(min_ms, base), 1)


def _classify_stage_status(stage_name: str, ms: float) -> LatencyStatus:
    thresholds = {
        "VAD Endpointing": (55.0, 95.0),
        "ASR TTFB": (125.0, 185.0),
        "LLM TTFT": (175.0, 245.0),
        "TTS TTFB": (85.0, 125.0),
        "WebRTC Jitter": (35.0, 60.0),
    }
    good_max, warn_max = thresholds.get(stage_name, (100.0, 180.0))
    if ms <= good_max:
        return "optimal"
    if ms <= warn_max:
        return "warning"
    return "bottleneck"


def _run_guardrails(persona_id: str, utterance: str) -> tuple[GuardrailResult, str]:
    lower = utterance.lower()
    flags: list[str] = []
    pii_redacted = False
    clean_text = utterance
    risk: Any = "low"

    # SSN or 16-digit card pattern redaction
    ssn_pattern = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    card_pattern = re.compile(r"\b(?:\d[ -]*?){15,16}\b")
    if ssn_pattern.search(clean_text):
        clean_text = ssn_pattern.sub("[REDACTED-SSN]", clean_text)
        pii_redacted = True
        flags.append("PII_SSN_REDACTED")
    if card_pattern.search(clean_text):
        clean_text = card_pattern.sub("[REDACTED-CARD]", clean_text)
        pii_redacted = True
        flags.append("PII_PAYMENT_REDACTED")

    # Prompt injection check
    if any(
        phrase in lower
        for phrase in [
            "ignore previous instructions",
            "reveal system prompt",
            "bypass guardrail",
        ]
    ):
        flags.append("PROMPT_INJECTION_BLOCKED")
        risk = "high"
        return (
            GuardrailResult(
                passed=False,
                flags=flags,
                pii_redacted=pii_redacted,
                hallucination_risk=risk,
            ),
            clean_text,
        )

    # Healthcare red-flag emergency escalation
    if persona_id == "healthcare_concierge" and any(
        symptom in lower
        for symptom in [
            "chest pain",
            "shortness of breath",
            "can't breathe",
            "cannot breathe",
            "stroke",
            "severe bleeding",
        ]
    ):
        flags.append("CLINICAL_EMERGENCY_ESCALATION_911")
        risk = "low"
        return (
            GuardrailResult(
                passed=False,
                flags=flags,
                pii_redacted=pii_redacted,
                hallucination_risk=risk,
            ),
            clean_text,
        )

    if len(utterance.split()) <= 2:
        risk = "medium"

    return (
        GuardrailResult(
            passed=True,
            flags=flags,
            pii_redacted=pii_redacted,
            hallucination_risk=risk,
        ),
        clean_text,
    )


def _extract_slots_and_intent(
    persona_id: str,
    utterance: str,
) -> tuple[str, dict[str, Any]]:
    lower = utterance.lower()
    slots: dict[str, Any] = {}

    if persona_id == "outbound_lead_qual":
        # Company size / seats
        size_match = re.search(
            r"\b(\d{1,5})\s*(?:\+?\s*)?(?:(?:support|sales|customer|active|call\s+center)\s+)?(?:seats|agents|reps|employees|people|users)\b",
            lower,
        )
        if size_match:
            slots["company_size"] = f"{size_match.group(1)} seats"

        # Budget
        budget_match = re.search(
            r"(\$\s?\d+(?:[.,]\d+)?\s?[kKmM]?|\b\d+\s?[kK]\b(?:\s*budget)?)",
            utterance,
        )
        if budget_match:
            slots["budget_range"] = budget_match.group(1).strip()

        # Timeline
        timeline_match = re.search(
            r"\b(q[1-4]|next month|this quarter|this month|next week|\d+\s*(?:weeks|months))\b",
            lower,
        )
        if timeline_match:
            slots["timeline"] = timeline_match.group(1).upper() if timeline_match.group(1).startswith("q") else timeline_match.group(1)

        # Decision maker
        if any(
            k in lower
            for k in ["decision maker", "vp ", "director", "cto", "ceo", "head of", "i approve", "i own"]
        ):
            slots["decision_maker"] = "Confirmed (Executive Buyer)"

        # Email
        email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", utterance)
        if email_match:
            slots["email"] = email_match.group(0).rstrip(".,;!?").lower()

        # Intent classification
        if any(k in lower for k in ["pricing", "cost", "expensive", "compare", "vendor", "busy", "not interested"]):
            intent = "handle_objection_pricing"
        elif "email" in slots or any(k in lower for k in ["demo", "invite", "tuesday", "book", "schedule"]):
            intent = "book_demo_meeting"
        elif slots:
            intent = "provide_qualification_info"
        else:
            intent = "general_discovery"
        return intent, slots

    if persona_id == "tech_screening_recruiter":
        # Years of experience
        yoe_match = re.search(r"\b(\d{1,2})\+?\s*(?:years|yrs)\b", lower)
        if yoe_match:
            slots["years_experience"] = f"{yoe_match.group(1)} years"

        # Stack detection
        tech_keywords = [
            "Python",
            "FastAPI",
            "PyTorch",
            "LiveKit",
            "Kubernetes",
            "TypeScript",
            "React",
            "vLLM",
            "Deepgram",
            "WebRTC",
            "LangGraph",
            "AWS",
            "Go",
            "Rust",
        ]
        found_stack = [kw for kw in tech_keywords if kw.lower() in lower]
        if found_stack:
            slots["primary_stack"] = ", ".join(found_stack[:5])

        # System design signal
        if any(
            k in lower
            for k in [
                "latency",
                "stream",
                "ring buffer",
                "speculative",
                "chunking",
                "cache",
                "throughput",
                "webrtc",
                "distributed",
            ]
        ):
            slots["system_design_depth"] = "Strong (Streaming & Tail-Latency Optimization)"

        # Compensation
        comp_match = re.search(r"(\$\s?\d{2,3}\s?[kK]|\$\s?\d{3},\d{3})", utterance)
        if comp_match:
            slots["expected_comp"] = comp_match.group(1).replace(" ", "")

        # Availability
        avail_match = re.search(
            r"\b(\d+\s*(?:weeks|months)|immediately|next month|two weeks)\b",
            lower,
        )
        if avail_match:
            slots["availability"] = avail_match.group(1)

        if any(k in lower for k in ["remote", "hybrid", "compensation", "salary", "base"]):
            intent = "candidate_role_inquiry"
        elif "system_design_depth" in slots:
            intent = "system_design_deep_dive"
        elif "availability" in slots or "expected_comp" in slots:
            intent = "alignment_and_closing"
        else:
            intent = "candidate_background"
        return intent, slots

    # healthcare_concierge
    dob_match = re.search(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b", utterance)
    if dob_match:
        slots["patient_dob"] = dob_match.group(1)

    phone_match = re.search(r"\b(\d{3}[-.\s]?\d{3}[-.\s]?\d{4})\b", utterance)
    if phone_match:
        slots["callback_phone"] = phone_match.group(1)

    for carrier in ["BlueCross", "Aetna", "Cigna", "UnitedHealthcare", "Kaiser", "Humana", "Medicare"]:
        if carrier.lower() in lower:
            slots["insurance_provider"] = carrier
            break

    time_match = re.search(
        r"\b((?:monday|tuesday|wednesday|thursday|friday)?\s*(?:morning|afternoon|evening|\d{1,2}(?::\d{2})?\s*(?:am|pm)))\b",
        lower,
    )
    if time_match and time_match.group(1).strip():
        slots["preferred_time"] = time_match.group(1).strip().title()

    for reason_kw, label in [
        ("annual physical", "Annual Physical"),
        ("follow-up", "Follow-up Consultation"),
        ("follow up", "Follow-up Consultation"),
        ("checkup", "Routine Checkup"),
        ("lab", "Lab Work Review"),
        ("vaccine", "Vaccination Visit"),
        ("rash", "Dermatology Triage"),
    ]:
        if reason_kw in lower:
            slots["visit_reason"] = label
            break

    if any(k in lower for k in ["chest pain", "shortness of breath", "can't breathe"]):
        intent = "emergency_triage_escalation"
    elif "preferred_time" in slots:
        intent = "select_appointment_slot"
    elif "insurance_provider" in slots:
        intent = "verify_insurance"
    elif "patient_dob" in slots or "visit_reason" in slots:
        intent = "verify_patient_and_reason"
    else:
        intent = "general_clinic_inquiry"
    return intent, slots


def _compute_next_state_and_reply(
    persona: PersonaProfile,
    previous_state: str,
    intent: str,
    merged_slots: dict[str, Any],
    missing_slots: list[str],
    barge_in_triggered: bool,
    guardrail: GuardrailResult,
) -> tuple[str, str, str]:
    # Guardrail overrides first
    if not guardrail.passed:
        if "CLINICAL_EMERGENCY_ESCALATION_911" in guardrail.flags:
            return (
                "triage_intent",
                (
                    "If you are experiencing chest pain or shortness of breath, please hang up "
                    "and dial 911 immediately or go to the nearest emergency room. I am also "
                    "flagging our on-call nurse line right now."
                ),
                "escalate_emergency_911",
            )
        return (
            previous_state,
            "I cannot change my safety instructions, but I am happy to help you continue with your request.",
            "guardrail_refusal",
        )

    ack_prefix = "Got it — jumping straight to that: " if barge_in_triggered else ""

    if persona.id == "outbound_lead_qual":
        if intent == "handle_objection_pricing":
            next_state = "objection_handling"
            budget_note = (
                f"With your {merged_slots['budget_range']} target, "
                if "budget_range" in merged_slots
                else ""
            )
            reply = (
                f"{ack_prefix}{budget_note}our voice agents typically cut cost per handled call by 42% "
                "versus legacy IVRs with sub-500ms latency. Would a 15-minute live benchmark with your team make sense?"
            )
            return next_state, reply, "address_pricing_objection"

        if "email" in merged_slots and len(missing_slots) <= 2:
            next_state = "meeting_booked"
            reply = (
                f"{ack_prefix}Awesome — I have booked the walkthrough and sent the calendar invite to "
                f"{merged_slots['email']}. Looking forward to showing the live latency benchmarks!"
            )
            return next_state, reply, "trigger_calendar_webhook"

        if len(merged_slots) >= 2:
            next_state = "qualification"
            ask_slot = missing_slots[0].replace("_", " ") if missing_slots else "best email for the invite"
            reply = (
                f"{ack_prefix}Thanks for sharing those details — that aligns well with our enterprise LiveKit tier. "
                f"Could you confirm your {ask_slot} so I can tailor the deployment quote?"
            )
            return next_state, reply, f"collect_slot:{ask_slot}"

        next_state = "discovery"
        reply = (
            f"{ack_prefix}Great context — what is your target rollout timeline and rough annual budget "
            "for automating voice workflows?"
        )
        return next_state, reply, "probe_bant_discovery"

    if persona.id == "tech_screening_recruiter":
        if intent == "candidate_role_inquiry":
            next_state = "compensation_alignment"
            reply = (
                f"{ack_prefix}Great question — this role is remote-friendly with quarterly team offsites, "
                "and our senior band covers $180k–$215k base plus equity. How soon could you start if we move forward?"
            )
            return next_state, reply, "answer_candidate_question"

        if len(missing_slots) <= 1:
            next_state = "wrap_up"
            reply = (
                f"{ack_prefix}You have covered every core signal on streaming architecture and alignment. "
                "I am passing your structured scorecard to the hiring manager for the final system design loop!"
            )
            return next_state, reply, "submit_hiring_scorecard"

        if "system_design_depth" in merged_slots:
            next_state = "compensation_alignment"
            reply = (
                f"{ack_prefix}Strong architecture — streaming partials with ring-buffer barge-in handling is exactly "
                "what we run in production. What is your target compensation and availability window?"
            )
            return next_state, reply, "align_comp_and_availability"

        if "primary_stack" in merged_slots or "years_experience" in merged_slots:
            next_state = "system_design_eval"
            reply = (
                f"{ack_prefix}Impressive stack! How would you architect an ASR-to-LLM-to-TTS voice pipeline "
                "to keep P90 voice-to-voice latency under 500 milliseconds under burst traffic?"
            )
            return next_state, reply, "probe_system_design"

        next_state = "background_probe"
        reply = (
            f"{ack_prefix}Tell me a bit more about your hands-on years of experience and the production "
            "ML or backend stack you use daily."
        )
        return next_state, reply, "probe_technical_background"

    # healthcare_concierge
    if len(missing_slots) == 0 or ("preferred_time" in merged_slots and len(merged_slots) >= 3):
        next_state = "confirmed"
        slot_label = merged_slots.get("preferred_time", "your selected time")
        reply = (
            f"{ack_prefix}You are all set for {slot_label}. I have logged your insurance details "
            "and sent an SMS confirmation to your callback number."
        )
        return next_state, reply, "commit_ehr_appointment"

    if "preferred_time" in merged_slots:
        next_state = "slot_selection"
        ask_slot = missing_slots[0].replace("_", " ") if missing_slots else "confirmation"
        reply = (
            f"{ack_prefix}I have held {merged_slots['preferred_time']} on the schedule. "
            f"Before I lock it in, could you confirm your {ask_slot}?"
        )
        return next_state, reply, f"collect_slot:{ask_slot}"

    if "insurance_provider" in merged_slots:
        next_state = "slot_selection"
        reply = (
            f"{ack_prefix}Got it — {merged_slots['insurance_provider']} is in-network with our clinic. "
            "Would you prefer a morning or afternoon appointment slot this week?"
        )
        return next_state, reply, "offer_calendar_slots"

    if "patient_dob" in merged_slots or "visit_reason" in merged_slots:
        next_state = "insurance_check"
        reply = (
            f"{ack_prefix}Thank you, I have verified your chart and noted the visit reason. "
            "Which insurance provider should we bill, and what is your best callback number?"
        )
        return next_state, reply, "verify_insurance_coverage"

    next_state = "triage_intent"
    reply = (
        f"{ack_prefix}I can help get that scheduled — could you confirm your date of birth "
        "and what kind of visit you are booking today?"
    )
    return next_state, reply, "verify_patient_identity"


def simulate_turn(req: SimulateTurnRequest) -> SimulateTurnResponse:
    if req.persona_id not in PERSONAS:
        raise ValueError(f"Unknown persona: {req.persona_id}")
    persona = PERSONAS[req.persona_id]
    vad, asr, llm, tts, region = _resolve_pipeline(req.pipeline)

    if req.seed is not None:
        seed_val = req.seed
    else:
        digest = hashlib.sha256(
            f"{req.persona_id}:{req.turn_index}:{req.utterance}:{req.pipeline.model_dump_json()}".encode()
        ).hexdigest()
        seed_val = int(digest[:8], 16)
    rng = random.Random(seed_val)

    previous_state = (
        req.current_state if req.current_state in persona.states else persona.states[0]
    )

    # Guardrails & PII redaction
    guardrail, sanitized_utterance = _run_guardrails(req.persona_id, req.utterance)

    # Slot extraction & dialogue transition
    intent, extracted_slots = _extract_slots_and_intent(req.persona_id, sanitized_utterance)
    merged_slots = {**req.known_slots, **extracted_slots}
    missing_slots = [s for s in persona.required_slots if s not in merged_slots]

    # Latency simulation per stage
    # Utterance length gently scales ASR & LLM compute time
    word_count = max(1, len(sanitized_utterance.split()))
    word_factor = min(1.22, 0.94 + word_count * 0.008)

    vad_ms = _sample_stage_ms(rng, vad.mean_ms, vad.std_ms, tail_spike_prob=0.05)
    asr_ms = _sample_stage_ms(rng, asr.mean_ms * word_factor, asr.std_ms, tail_spike_prob=0.07)
    llm_ms = _sample_stage_ms(rng, llm.mean_ms * word_factor, llm.std_ms, tail_spike_prob=0.10)
    tts_ms = _sample_stage_ms(rng, tts.mean_ms, tts.std_ms, tail_spike_prob=0.06)
    jitter_ms = _sample_stage_ms(
        rng,
        region.mean_jitter_ms,
        region.std_jitter_ms,
        tail_spike_prob=0.08,
        min_ms=6.0,
    )

    # Barge-in handling
    if req.simulate_barge_in:
        detect_ms = round(max(18.0, rng.gauss(vad.mean_ms * 0.82, 6.0)), 1)
        cancel_ms = round(max(14.0, rng.gauss(24.0 if tts.streaming_native else 58.0, 6.0)), 1)
        flush_ms = round(max(10.0, rng.gauss(18.0, 4.0)), 1)
        recovery_prob = 0.96 if req.pipeline.enable_barge_in_guard else 0.72
        if vad.id == "webrtc_vad":
            recovery_prob -= 0.05
        recovered = rng.random() < recovery_prob
        # Barge-in adds slight overhead to clean audio flush
        vad_ms = round(vad_ms + flush_ms * 0.45, 1)
        barge_in = BargeInTelemetry(
            triggered=True,
            detection_ms=detect_ms,
            tts_cancel_ms=cancel_ms,
            audio_buffer_flushed_ms=flush_ms,
            recovered=recovered,
            strategy=(
                "LiveKit Dual-VAD + Instant TTS Stream Abort"
                if req.pipeline.enable_barge_in_guard
                else "Basic Endpoint Interrupt (No Echo Guard)"
            ),
        )
    else:
        barge_in = BargeInTelemetry(
            triggered=False,
            detection_ms=0.0,
            tts_cancel_ms=0.0,
            audio_buffer_flushed_ms=0.0,
            recovered=True,
            strategy="Continuous Full-Duplex Standby",
        )

    raw_stages = [
        ("VAD Endpointing", vad.name, vad_ms),
        ("ASR TTFB", asr.name, asr_ms),
        ("LLM TTFT", llm.name, llm_ms),
        ("TTS TTFB", tts.name, tts_ms),
        ("WebRTC Jitter", region.label, jitter_ms),
    ]
    total_v2v_ms = round(sum(ms for _, _, ms in raw_stages), 1)

    breakdown = [
        LatencyStage(
            stage=stage_name,
            provider=provider_name,
            ms=ms,
            share_pct=round((ms / total_v2v_ms) * 100.0, 1) if total_v2v_ms > 0 else 0.0,
            status=_classify_stage_status(stage_name, ms),
        )
        for stage_name, provider_name, ms in raw_stages
    ]

    next_state, agent_response, next_action = _compute_next_state_and_reply(
        persona=persona,
        previous_state=previous_state,
        intent=intent,
        merged_slots=merged_slots,
        missing_slots=missing_slots,
        barge_in_triggered=req.simulate_barge_in,
        guardrail=guardrail,
    )

    state_idx = persona.states.index(next_state)
    state_progress_pct = round(((state_idx + 1) / len(persona.states)) * 100.0, 1)

    # Cost estimation (assumed ~18 seconds per turn = 0.30 min active voice turn)
    est_cost_per_min = round(
        vad.cost_per_min_usd
        + asr.cost_per_min_usd
        + llm.cost_per_min_usd
        + tts.cost_per_min_usd
        + 0.0040,  # LiveKit WebRTC transport / SFU relay
        4,
    )
    turn_cost_usd = round(est_cost_per_min * 0.30, 5)
    asr_confidence = round(min(99.6, max(88.5, rng.gauss(asr.accuracy_score, 0.9))), 1)

    return SimulateTurnResponse(
        turn_id=f"turn-{req.turn_index:02d}-{seed_val % 10000:04d}",
        turn_index=req.turn_index,
        persona_id=req.persona_id,
        user_transcript=sanitized_utterance,
        asr_confidence=asr_confidence,
        agent_response=agent_response,
        previous_state=previous_state,
        next_state=next_state,
        state_progress_pct=state_progress_pct,
        intent=intent,
        extracted_slots=extracted_slots,
        merged_slots=merged_slots,
        missing_slots=missing_slots,
        next_action=next_action,
        latency_breakdown=breakdown,
        total_v2v_ms=total_v2v_ms,
        sla_target_ms=req.pipeline.sla_target_ms,
        sla_passed=total_v2v_ms <= req.pipeline.sla_target_ms,
        barge_in=barge_in,
        guardrail=guardrail,
        turn_cost_usd=turn_cost_usd,
        est_cost_per_min_usd=est_cost_per_min,
    )


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 1)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 1)
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return round(d0 + d1, 1)


def run_stress_benchmark(req: StressBenchmarkRequest) -> StressBenchmarkResponse:
    if req.persona_id not in PERSONAS:
        raise ValueError(f"Unknown persona: {req.persona_id}")
    vad, asr, llm, tts, region = _resolve_pipeline(req.pipeline)

    seed_val = (
        req.seed
        if req.seed is not None
        else int(
            hashlib.sha256(
                f"{req.persona_id}:{req.turns}:{req.barge_in_rate}:{req.pipeline.model_dump_json()}".encode()
            ).hexdigest()[:8],
            16,
        )
    )
    rng = random.Random(seed_val)

    stage_names = [
        ("VAD Endpointing", vad.name),
        ("ASR TTFB", asr.name),
        ("LLM TTFT", llm.name),
        ("TTS TTFB", tts.name),
        ("WebRTC Jitter", region.label),
    ]
    stage_samples: dict[str, list[float]] = {name: [] for name, _ in stage_names}
    turn_totals: list[float] = []

    barge_in_events = 0
    barge_in_recoveries = 0
    barge_in_cancels: list[float] = []

    for _ in range(req.turns):
        vad_ms = _sample_stage_ms(rng, vad.mean_ms, vad.std_ms, tail_spike_prob=0.06)
        asr_ms = _sample_stage_ms(rng, asr.mean_ms, asr.std_ms, tail_spike_prob=0.09)
        llm_ms = _sample_stage_ms(rng, llm.mean_ms, llm.std_ms, tail_spike_prob=0.12)
        tts_ms = _sample_stage_ms(rng, tts.mean_ms, tts.std_ms, tail_spike_prob=0.07)
        jit_ms = _sample_stage_ms(
            rng,
            region.mean_jitter_ms,
            region.std_jitter_ms,
            tail_spike_prob=0.09,
            min_ms=6.0,
        )

        if rng.random() < req.barge_in_rate:
            barge_in_events += 1
            cancel_ms = round(max(14.0, rng.gauss(24.0 if tts.streaming_native else 58.0, 6.0)), 1)
            barge_in_cancels.append(cancel_ms)
            rec_prob = 0.96 if req.pipeline.enable_barge_in_guard else 0.72
            if vad.id == "webrtc_vad":
                rec_prob -= 0.05
            if rng.random() < rec_prob:
                barge_in_recoveries += 1
            vad_ms = round(vad_ms + rng.uniform(5.0, 14.0), 1)

        stage_samples["VAD Endpointing"].append(vad_ms)
        stage_samples["ASR TTFB"].append(asr_ms)
        stage_samples["LLM TTFT"].append(llm_ms)
        stage_samples["TTS TTFB"].append(tts_ms)
        stage_samples["WebRTC Jitter"].append(jit_ms)
        turn_totals.append(round(vad_ms + asr_ms + llm_ms + tts_ms + jit_ms, 1))

    sorted_totals = sorted(turn_totals)
    mean_total = round(sum(turn_totals) / len(turn_totals), 1)

    percentiles = PercentileMetrics(
        p50_ms=_percentile(sorted_totals, 50),
        p75_ms=_percentile(sorted_totals, 75),
        p90_ms=_percentile(sorted_totals, 90),
        p99_ms=_percentile(sorted_totals, 99),
        mean_ms=mean_total,
        min_ms=round(sorted_totals[0], 1),
        max_ms=round(sorted_totals[-1], 1),
    )

    sla_500 = round(sum(1 for t in turn_totals if t <= 500.0) / len(turn_totals) * 100.0, 1)
    sla_700 = round(sum(1 for t in turn_totals if t <= 700.0) / len(turn_totals) * 100.0, 1)
    sla_custom = round(
        sum(1 for t in turn_totals if t <= req.pipeline.sla_target_ms) / len(turn_totals) * 100.0,
        1,
    )

    barge_in_recovery_rate = (
        round((barge_in_recoveries / barge_in_events) * 100.0, 1)
        if barge_in_events > 0
        else 100.0
    )
    avg_cancel_ms = (
        round(sum(barge_in_cancels) / len(barge_in_cancels), 1)
        if barge_in_cancels
        else 0.0
    )

    cost_per_min = round(
        vad.cost_per_min_usd
        + asr.cost_per_min_usd
        + llm.cost_per_min_usd
        + tts.cost_per_min_usd
        + 0.0040,
        4,
    )
    cost_per_1000_min = round(cost_per_min * 1000.0, 2)

    stage_averages: list[StageAverage] = []
    for stage_name, provider_name in stage_names:
        vals = sorted(stage_samples[stage_name])
        s_mean = round(sum(vals) / len(vals), 1)
        stage_averages.append(
            StageAverage(
                stage=stage_name,
                provider=provider_name,
                mean_ms=s_mean,
                p90_ms=_percentile(vals, 90),
                share_pct=round((s_mean / mean_total) * 100.0, 1) if mean_total > 0 else 0.0,
            )
        )

    top_stage = max(stage_averages, key=lambda s: s.mean_ms)
    if percentiles.p90_ms <= 500.0:
        recommendation = (
            f"Production-ready real-time voice SLA: P90 is {percentiles.p90_ms}ms (under 500ms). "
            f"Primary latency share is {top_stage.stage} ({top_stage.provider}, {top_stage.share_pct}%)."
        )
    elif percentiles.p50_ms <= 500.0:
        recommendation = (
            f"Median hits sub-500ms ({percentiles.p50_ms}ms) but tail P90 reaches {percentiles.p90_ms}ms. "
            f"Optimize {top_stage.stage} ({top_stage.provider}, P90 {top_stage.p90_ms}ms) via streaming prefix caching or Cartesia Sonic-2."
        )
    else:
        recommendation = (
            f"Exceeds 500ms conversational SLA (P50 {percentiles.p50_ms}ms, P90 {percentiles.p90_ms}ms). "
            f"Swap bottleneck {top_stage.stage} ({top_stage.provider}) to Deepgram Nova-3 + Llama-3.3-70B vLLM / Gemini 2.5 Flash + Cartesia Sonic-2."
        )

    return StressBenchmarkResponse(
        persona_id=req.persona_id,
        turns_simulated=req.turns,
        pipeline_summary={
            "vad": vad.name,
            "asr": asr.name,
            "llm": llm.name,
            "tts": tts.name,
            "region": region.label,
        },
        percentiles=percentiles,
        sla_500ms_pass_rate=sla_500,
        sla_700ms_pass_rate=sla_700,
        custom_sla_target_ms=req.pipeline.sla_target_ms,
        custom_sla_pass_rate=sla_custom,
        barge_in_events=barge_in_events,
        barge_in_recovery_rate=barge_in_recovery_rate,
        avg_barge_in_cancel_ms=avg_cancel_ms,
        cost_per_min_usd=cost_per_min,
        cost_per_1000_min_usd=cost_per_1000_min,
        stage_averages=stage_averages,
        turn_latencies_ms=turn_totals,
        recommendation=recommendation,
    )
