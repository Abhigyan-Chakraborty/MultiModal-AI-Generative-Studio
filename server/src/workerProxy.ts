import http from "node:http";
import https from "node:https";
import { Response } from "express";

export interface AppConfig {
  ollamaUrl: string;
  ollamaModel: string;
  aiWorkerUrl: string;
  aiWorkerTimeoutMs: number;
  maxPayloadMb: number;
  frontendDistDir?: string;
  fetchImpl?: typeof fetch;
}

export function workerUrl(config: AppConfig, endpointPath: string): string {
  return `${config.aiWorkerUrl.replace(/\/$/, "")}${endpointPath}`;
}

export function requestViaNodeHttp(
  method: "GET" | "POST" | "PUT" | "DELETE",
  targetUrl: string,
  payload: Record<string, unknown> | undefined,
  timeoutMs: number
): Promise<{ ok: boolean; status: number; text: string }> {
  return new Promise((resolve, reject) => {
    const parsed = new URL(targetUrl);
    const hasBody = payload !== undefined && method !== "GET" && method !== "DELETE";
    const body = hasBody ? Buffer.from(JSON.stringify(payload), "utf8") : undefined;
    const transport = parsed.protocol === "https:" ? https : http;
    const headers: Record<string, string | number> = {
      Connection: "close",
    };
    if (body) {
      headers["Content-Type"] = "application/json";
      headers["Content-Length"] = body.length;
    }
    const req = transport.request(
      {
        hostname: parsed.hostname,
        port: parsed.port || (parsed.protocol === "https:" ? 443 : 80),
        path: `${parsed.pathname}${parsed.search}`,
        method,
        agent: false,
        headers,
        timeout: timeoutMs,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (chunk: Buffer) => chunks.push(chunk));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          const status = res.statusCode ?? 500;
          resolve({ ok: status >= 200 && status < 300, status, text });
        });
      }
    );
    req.on("timeout", () => {
      req.destroy(new Error(`AI worker request timed out after ${Math.round(timeoutMs / 1000)}s`));
    });
    req.on("error", (err) => reject(err));
    if (body) req.write(body);
    req.end();
  });
}

export function postJsonViaNodeHttp(
  targetUrl: string,
  payload: Record<string, unknown>,
  timeoutMs: number
): Promise<{ ok: boolean; status: number; text: string }> {
  return requestViaNodeHttp("POST", targetUrl, payload, timeoutMs);
}

export async function requestWorkerJson(
  config: AppConfig,
  method: "GET" | "POST" | "PUT" | "DELETE",
  endpointPath: string,
  payload: Record<string, unknown> | undefined,
  timeoutMs: number
): Promise<{ ok: boolean; status: number; rawText: string; data?: Record<string, unknown> }> {
  const targetUrl = workerUrl(config, endpointPath);
  const fetchImpl = config.fetchImpl || fetch;

  let ok = false;
  let status = 500;
  let rawText = "";

  if (config.fetchImpl) {
    const r = await fetchImpl(targetUrl, {
      method,
      headers: payload ? { "Content-Type": "application/json" } : undefined,
      signal: AbortSignal.timeout(timeoutMs),
      body: payload ? JSON.stringify(payload) : undefined,
    });
    ok = r.ok;
    status = r.status;
    rawText = await r.text().catch(() => "");
  } else {
    // Route all live worker HTTP calls through node:http with Connection: close
    // to prevent undici keep-alive socket resets during heavy GPU/GIL transfers.
    const r = await requestViaNodeHttp(method, targetUrl, payload, timeoutMs);
    ok = r.ok;
    status = r.status;
    rawText = r.text;
  }

  let data: Record<string, unknown> | undefined;
  if (ok && rawText) {
    data = JSON.parse(rawText) as Record<string, unknown>;
  }
  return { ok, status, rawText, data };
}

export async function proxyWorkerJson(
  config: AppConfig,
  method: "GET" | "POST" | "PUT" | "DELETE",
  endpointPath: string,
  payload: Record<string, unknown> | undefined,
  timeoutMs: number,
  res: Response
): Promise<void> {
  try {
    const r = await requestWorkerJson(config, method, endpointPath, payload, timeoutMs);
    if (!r.ok) {
      res.status(r.status).json({ error: r.rawText || "AI worker request failed." });
      return;
    }
    res.json(r.data ?? {});
  } catch (err) {
    res.status(502).json({
      error: "Could not reach Python AI worker.",
      detail: err instanceof Error ? err.message : String(err),
    });
  }
}

export async function forwardToWorker(
  config: AppConfig,
  endpointPath: string,
  payload: Record<string, unknown>,
  resolved: {
    promptInfo: unknown;
    finalPrompt: string;
    finalNegative: string;
  },
  res: Response
): Promise<void> {
  const targetUrl = workerUrl(config, endpointPath);
  try {
    let ok = false;
    let status = 500;
    let rawText = "";

    if (config.fetchImpl) {
      const workerResp = await config.fetchImpl(targetUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(config.aiWorkerTimeoutMs),
        body: JSON.stringify(payload),
      });
      ok = workerResp.ok;
      status = workerResp.status;
      rawText = await workerResp.text().catch(() => "");
    } else {
      // Bypass undici's 5-minute default headersTimeout & pooled keep-alive resets
      const result = await postJsonViaNodeHttp(targetUrl, payload, config.aiWorkerTimeoutMs);
      ok = result.ok;
      status = result.status;
      rawText = result.text;
    }

    if (!ok) {
      res.status(status).json({
        error: "AI worker failed to process region.",
        detail: rawText || "Worker error",
        promptInfo: resolved.promptInfo,
      });
      return;
    }

    const data = JSON.parse(rawText) as Record<string, unknown>;
    res.json({
      resultB64: data.result_b64,
      seed: data.seed,
      modelId: data.model_id,
      cropBox: data.crop_box,
      inferenceSize: data.inference_size,
      elapsedMs: data.elapsed_ms,
      usedPrompt: resolved.finalPrompt,
      usedNegativePrompt: resolved.finalNegative,
      promptInfo: resolved.promptInfo,
    });
  } catch (err) {
    res.status(502).json({
      error: "Could not reach Python Diffusers AI worker.",
      detail: err instanceof Error ? err.message : String(err),
      promptInfo: resolved.promptInfo,
    });
  }
}
