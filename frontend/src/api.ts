export type Mode = "mock" | "groq";

export interface Session {
  session_id: string;
  state: "active" | "suspended" | "ended";
  simulation_mode: Mode;
  created_at: string;
  updated_at: string;
  expires_at: string;
  turn_count: number;
}

export interface Safety {
  reason: "distress" | "immediate_danger" | "manual_stop" | "provider_unavailable" | "safety_uncertain";
  message: string;
  provider_issue: string | null;
}

export interface SessionStart extends Session {
  reply: string;
}

export interface Turn extends Session {
  turn_id: string;
  speaker: "margaret" | "facilitator";
  reply: string;
  safety: Safety | null;
  local_recovery?: boolean;
}

export interface Feedback {
  label: string;
  outcome: "refusal_respected" | "voluntary_agreement" | "consent_withdrawn" | "no_agreement" | "safety_stop";
  items: {
    topic: "communication" | "consent" | "dignity";
    assessment: "strength" | "needs_practice" | "mixed" | "insufficient_evidence";
    strength: string | null;
    improvement: string;
    example: string;
    evidence: { turn: number; quote: string; signal: string }[];
  }[];
  completed_turns: number;
  completion: "ended" | "incomplete" | "technical_interruption" | "safety_stop";
  reflection: string;
}

export type VoiceSource = "groq" | "gemini";

export class ApiError extends Error {
  constructor(public status: number, message: string, public code?: string, public retryAfter = 0) {
    super(message);
  }
}

export function errorText(error: unknown, fallback: string) {
  return error instanceof ApiError ? error.message : fallback;
}

export function sessionPath(session: Session, suffix = "") {
  return "/api/sessions/" + session.session_id + suffix;
}

async function request(path: string, init: RequestInit = {}) {
  const timeout = AbortSignal.timeout(20_000);
  const signal = init.signal ? AbortSignal.any([init.signal, timeout]) : timeout;
  const response = await fetch(path, { cache: "no-store", ...init, signal });
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new ApiError(response.status, data?.detail?.message ?? "The simulator could not complete that request.",
      data?.detail?.code, Number(response.headers.get("Retry-After")) || 0);
  }
  return response;
}

export async function getConfig(signal: AbortSignal): Promise<{ simulation_mode: Mode; tts_provider?: "gemini" | "browser" }> {
  const data = await (await request("/api/config", { signal })).json();
  if (data.simulation_mode !== "mock" && data.simulation_mode !== "groq") {
    throw new ApiError(502, "Could not identify the simulation mode.");
  }
  return data;
}

export async function post<T>(path: string, signal: AbortSignal, data?: object): Promise<T> {
  return (await request(path, {
    method: "POST", signal,
    headers: data ? { "Content-Type": "application/json" } : undefined,
    body: data ? JSON.stringify(data) : undefined,
  })).json();
}

export async function transcribe(session: Session, audio: Blob, signal: AbortSignal):
  Promise<{ text: string } | (Session & { safety: Safety })> {
  const form = new FormData();
  form.set("file", audio, "practice.wav");
  const response = await request(sessionPath(session, "/transcriptions"), { method: "POST", signal, body: form });
  return response.json();
}

export async function getSpeech(session: Session, turnId: string | null, signal: AbortSignal):
  Promise<{ blob: Blob; source: VoiceSource } | null> {
  const response = await request(sessionPath(session, "/speech"), {
    method: "POST", signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ turn_id: turnId }),
  });
  if (response.status === 204) return null;
  const source = response.headers.get("X-CareSim-Voice-Source");
  if (source !== "groq" && source !== "gemini") return null;
  return { blob: await response.blob(), source };
}
