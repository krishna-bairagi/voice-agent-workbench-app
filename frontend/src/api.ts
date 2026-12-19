import type {
  PresetsResponse,
  SimulateTurnRequest,
  SimulateTurnResponse,
  StressBenchmarkRequest,
  StressBenchmarkResponse,
} from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function fetchHealth(): Promise<{ status: string; service: string; version: string }> {
  return requestJson("/api/health");
}

export function fetchPresets(): Promise<PresetsResponse> {
  return requestJson("/api/presets");
}

export function simulateTurn(payload: SimulateTurnRequest): Promise<SimulateTurnResponse> {
  return requestJson("/api/simulate-turn", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runStressBenchmark(
  payload: StressBenchmarkRequest
): Promise<StressBenchmarkResponse> {
  return requestJson("/api/stress-benchmark", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
