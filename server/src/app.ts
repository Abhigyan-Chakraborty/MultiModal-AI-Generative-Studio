import fs from "node:fs";
import path from "node:path";
import express, { Request, Response } from "express";
import cors from "cors";
import { checkOllamaHealth } from "./ollamaClient";
import { createBlendRouter } from "./routes/blendRoutes";
import { createMusicSfxRouter } from "./routes/musicSfxRoutes";
import { createVideoRouter } from "./routes/videoRoutes";
import { createVoiceRouter } from "./routes/voiceRoutes";
import { AppConfig, postJsonViaNodeHttp, proxyWorkerJson, workerUrl } from "./workerProxy";

export type { AppConfig } from "./workerProxy";

export function createApp(config: AppConfig) {
  const app = express();
  const fetchImpl = config.fetchImpl || fetch;

  app.use(cors());
  app.use(express.json({ limit: `${config.maxPayloadMb}mb` }));

  app.get("/api/health", async (_req: Request, res: Response) => {
    const [ollama, aiWorker] = await Promise.all([
      checkOllamaHealth(config.ollamaUrl, config.ollamaModel, fetchImpl),
      (async () => {
        try {
          const r = await fetchImpl(workerUrl(config, "/health"), {
            signal: AbortSignal.timeout(3000),
          });
          if (!r.ok) {
            return { reachable: false, status: "error", error: `HTTP ${r.status}` };
          }
          const data = await r.json();
          return { reachable: true, ...(data as Record<string, unknown>) };
        } catch (err) {
          return {
            reachable: false,
            status: "offline",
            error: err instanceof Error ? err.message : String(err),
          };
        }
      })(),
    ]);

    res.json({
      server: "ok",
      ollama,
      aiWorker,
    });
  });

  app.post("/api/decode-image", async (req: Request, res: Response) => {
    const { imageB64, filename } = req.body ?? {};
    if (!imageB64 || typeof imageB64 !== "string") {
      res.status(400).json({ error: "imageB64 is required." });
      return;
    }

    const targetUrl = workerUrl(config, "/decode-image");
    try {
      let ok = false;
      let status = 500;
      let rawText = "";
      if (config.fetchImpl) {
        const r = await config.fetchImpl(targetUrl, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_b64: imageB64, filename }),
        });
        ok = r.ok;
        status = r.status;
        rawText = await r.text().catch(() => "");
      } else {
        const r = await postJsonViaNodeHttp(
          targetUrl,
          { image_b64: imageB64, filename },
          30000
        );
        ok = r.ok;
        status = r.status;
        rawText = r.text;
      }

      if (!ok) {
        res.status(status).json({ error: rawText || "Image decode failed." });
        return;
      }
      const data = JSON.parse(rawText) as Record<string, unknown>;
      res.json({
        dataUrl: data.data_url,
        width: data.width,
        height: data.height,
        format: data.format,
      });
    } catch (err) {
      res.status(502).json({
        error: "Could not reach image decoder service.",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  app.post("/api/abort", async (req: Request, res: Response) => {
    const { requestId } = req.body ?? {};
    await proxyWorkerJson(config, "POST", "/abort", { request_id: requestId ?? null }, 5000, res);
  });

  app.post("/api/analyze-media", async (req: Request, res: Response) => {
    const { filename, mimeType, dataB64 } = req.body ?? {};
    if (!filename || !dataB64) {
      res.status(400).json({ error: "filename and dataB64 are required." });
      return;
    }
    await proxyWorkerJson(
      config,
      "POST",
      "/analyze-media",
      { filename, mime_type: mimeType, data_b64: dataB64 },
      60000,
      res
    );
  });

  // Domain routers MUST be mounted before the static SPA catch-all
  app.use(createBlendRouter(config));
  app.use(createVoiceRouter(config));
  app.use(createVideoRouter(config));
  app.use(createMusicSfxRouter(config));

  if (config.frontendDistDir && fs.existsSync(config.frontendDistDir)) {
    app.use(express.static(config.frontendDistDir));
    app.get("*", (_req: Request, res: Response) => {
      res.sendFile(path.join(config.frontendDistDir!, "index.html"));
    });
  }

  // Always return JSON for Express/body-parser errors (e.g. PayloadTooLargeError) instead of HTML
  app.use((err: any, _req: Request, res: Response, _next: express.NextFunction) => {
    const status = typeof err?.status === "number" ? err.status : 500;
    const message = err?.message || "Internal server error.";
    res.status(status).json({ error: message });
  });

  return app;
}
