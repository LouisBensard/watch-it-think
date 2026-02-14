import type {
  AttentionResponse,
  CompareResponse,
  HeadsResponse,
  InductionSequenceResponse,
  LensResponse,
  ModelInfo,
  SteerResponse,
  Token,
} from "./types";

// Empty in production (same origin); http://localhost:8000 in development.
const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function errorFrom(res: Response): Promise<ApiError> {
  if (res.status === 429) return new ApiError("Too many requests. Wait a few seconds and try again.", 429);
  let detail = `${res.status} ${res.statusText}`;
  try {
    const body: unknown = await res.json();
    if (body && typeof body === "object" && "detail" in body) {
      const d = (body as { detail: unknown }).detail;
      detail = typeof d === "string" ? d : "The request was not valid.";
    }
  } catch {
    // not JSON; keep the status line
  }
  return new ApiError(detail, res.status);
}

async function request<T>(path: string, init: RequestInit & { signal?: AbortSignal }): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, init);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError("Can't reach the server. Check your connection and retry.", 0);
  }
  if (!res.ok) throw await errorFrom(res);
  return (await res.json()) as T;
}

function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export const api = {
  models: (signal?: AbortSignal) => request<ModelInfo[]>("/api/models", { signal }),
  lens: (model: string, tokenIds: number[], position: number, followModel: boolean, signal?: AbortSignal) =>
    post<LensResponse>("/api/lens", { model, token_ids: tokenIds, position, follow_model: followModel }, signal),
  attention: (model: string, tokenIds: number[], position: number, layer: number, head: number, signal?: AbortSignal) =>
    post<AttentionResponse>("/api/attention", { model, token_ids: tokenIds, position, layer, head }, signal),
  heads: (model: string, signal?: AbortSignal) =>
    request<HeadsResponse>(`/api/heads?model=${encodeURIComponent(model)}`, { signal }),
  inductionSequence: (model: string, seed: number, signal?: AbortSignal) =>
    post<InductionSequenceResponse>("/api/induction-sequence", { model, seed }, signal),
  steer: (
    body: { model: string; prompt: string; toward: string; away: string; layer: number; strength: number; seed: number },
    signal?: AbortSignal,
  ) => post<SteerResponse>("/api/steer", body, signal),
  compare: (signal?: AbortSignal) => request<CompareResponse>("/api/compare", { signal }),
};

interface GenerateBody {
  model: string;
  prompt: string;
  max_new_tokens: number;
  temperature: number;
  seed: number;
  greedy_first?: boolean;
}

/** POST /api/generate and call `onToken` for every server-sent token event until `done`. */
export async function streamGenerate(
  body: GenerateBody,
  onToken: (token: Token) => void,
  signal?: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError("Can't reach the server. Check your connection and retry.", 0);
  }
  if (!res.ok || !res.body) throw await errorFrom(res);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary = buffer.indexOf("\n\n");
    while (boundary >= 0) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf("\n\n");
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (event === "done") return;
      if (event === "error") {
        const parsed = JSON.parse(data || "{}") as { detail?: string };
        throw new ApiError(parsed.detail ?? "Generation failed.", 500);
      }
      const t = JSON.parse(data) as { id: number; text: string; is_prompt: boolean };
      onToken({ id: t.id, text: t.text, isPrompt: t.is_prompt });
    }
  }
  throw new ApiError("The stream ended early. Retry.", 0);
}
