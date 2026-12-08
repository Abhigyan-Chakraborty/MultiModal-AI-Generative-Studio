import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { AddressInfo } from "node:net";
import { createApp } from "../src/app";

function makeMockFetch(options: { ollamaOnline?: boolean } = {}): typeof fetch {
  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/tags")) {
      if (!options.ollamaOnline) {
        throw new Error("ECONNREFUSED");
      }
      return new Response(
        JSON.stringify({ models: [{ name: "llama3.2:latest" }] }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.endsWith("/api/chat")) {
      if (!options.ollamaOnline) {
        throw new Error("ECONNREFUSED");
      }
      return new Response(
        JSON.stringify({
          message: {
            content: JSON.stringify({
              positivePrompt:
                "dark walnut wood tabletop, subtle grain, soft studio reflections, realistic edges",
              negativePrompt: "cartoon, seam, blurry",
              recommendedStrength: 0.78,
              recommendedGuidance: 7.2,
              reasoning: "Matched indoor studio reflections.",
            }),
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.endsWith("/health")) {
      return new Response(
        JSON.stringify({ status: "ready", mode: "mock", cuda_available: false }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.endsWith("/inpaint") || url.endsWith("/synthesize-blend")) {
      const body = JSON.parse(String(init?.body || "{}"));
      return new Response(
        JSON.stringify({
          result_b64: "data:image/png;base64,MOCKRESULT",
          seed: 777,
          model_id: "mock-inpaint",
          crop_box: [0, 0, 512, 512],
          inference_size: [512, 512],
          elapsed_ms: 42,
          echoed_prompt: body.prompt,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    return new Response("Not Found", { status: 404 });
  }) as typeof fetch;
}

test("GET /api/health reports ollama and aiWorker status", async () => {
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: makeMockFetch({ ollamaOnline: true }),
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/health`);
    assert.equal(res.status, 200);
    const json = (await res.json()) as any;
    assert.equal(json.ollama.reachable, true);
    assert.equal(json.ollama.modelAvailable, true);
    assert.equal(json.aiWorker.reachable, true);
  } finally {
    srv.close();
  }
});

test("POST /api/enhance-prompt falls back gracefully when Ollama is offline", async () => {
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: makeMockFetch({ ollamaOnline: false }),
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/enhance-prompt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "make the sky golden hour" }),
    });
    assert.equal(res.status, 200);
    const json = (await res.json()) as any;
    assert.equal(json.enhancedBy, "fallback");
    assert.match(json.positivePrompt, /golden hour/i);
  } finally {
    srv.close();
  }
});

test("POST /api/inpaint enhances prompt via Ollama and forwards to AI worker", async () => {
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: makeMockFetch({ ollamaOnline: true }),
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/inpaint`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        imageB64: "data:image/png;base64,AAA",
        maskB64: "data:image/png;base64,BBB",
        prompt: "walnut wood surface",
        autoEnhance: true,
      }),
    });
    assert.equal(res.status, 200);
    const json = (await res.json()) as any;
    assert.equal(json.resultB64, "data:image/png;base64,MOCKRESULT");
    assert.equal(json.promptInfo.enhancedBy, "ollama");
    assert.match(json.usedPrompt, /dark walnut wood tabletop/);
  } finally {
    srv.close();
  }
});

test("POST /api/synthesize-blend enhances blend interaction prompt and forwards stamp payload", async () => {
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: makeMockFetch({ ollamaOnline: true }),
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/synthesize-blend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        targetImageB64: "data:image/png;base64,TARGET",
        sourceStampB64: "data:image/png;base64,STAMP",
        targetMaskB64: "data:image/png;base64,MASK",
        placement: { x: 40, y: 50, width: 120, height: 120, rotationDeg: 10 },
        prompt: "blend the trophy naturally onto the table with realistic reflections",
        autoEnhance: true,
      }),
    });
    assert.equal(res.status, 200);
    const json = (await res.json()) as any;
    assert.equal(json.resultB64, "data:image/png;base64,MOCKRESULT");
    assert.equal(json.promptInfo.enhancedBy, "ollama");
  } finally {
    srv.close();
  }
});

test("POST /api/enhance-prompt in reference_blend mode clamps exact_blend to 0 strength and strips filenames", async () => {
  const customFetch = (async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api/chat")) {
      return new Response(
        JSON.stringify({
          message: {
            content: JSON.stringify({
              presetId: "exact_blend",
              positivePrompt:
                "stamp mask cutout from gotchaa.png, warm stadium skin tone, soft contact shadow, clean edges",
              negativePrompt: "seam, morphing",
              recommendedStrength: 0.72,
              recommendedGuidance: 7.0,
              reasoning: "Keep face exact.",
            }),
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    return new Response("Not Found", { status: 404 });
  }) as typeof fetch;

  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: customFetch,
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/enhance-prompt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: "Realistic amalgamation, retain facial structure, no morphing at all",
        mode: "reference_blend",
      }),
    });
    assert.equal(res.status, 200);
    const json = (await res.json()) as any;
    assert.equal(json.presetId, "exact_blend");
    assert.equal(json.recommendedStrength, 0);
    assert.doesNotMatch(json.positivePrompt, /gotchaa\.png|stamp|mask|cutout/i);
  } finally {
    srv.close();
  }
});

test("POST /api/inpaint supports whole-image prompt edit without maskB64", async () => {
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: makeMockFetch({ ollamaOnline: true }),
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/inpaint`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        imageB64: "data:image/png;base64,AAA",
        wholeImage: true,
        prompt: "transform lighting to warm golden hour sunset",
      }),
    });
    assert.equal(res.status, 200);
    const json = (await res.json()) as any;
    assert.equal(json.resultB64, "data:image/png;base64,MOCKRESULT");
  } finally {
    srv.close();
  }
});

test("POST /api/enhance-prompt in whole_edit mode enforces >= 0.85 strength for subject creation", async () => {
  const customFetch = (async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/api/chat")) {
      return new Response(
        JSON.stringify({
          message: {
            content: JSON.stringify({
              positivePrompt:
                "classical marble statue of an explorer standing gracefully in a misty courtyard at dusk, realistic stone texture",
              negativePrompt: "marble, no courtyard, explorer, blurry, deformed, cartoon",
              recommendedStrength: 0.45,
              recommendedGuidance: 7.2,
              reasoning: "Too-low strength suggested by LLM.",
            }),
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    return new Response("Not Found", { status: 404 });
  }) as typeof fetch;

  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: customFetch,
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/enhance-prompt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: "create a classical marble statue standing in the courtyard",
        mode: "whole_edit",
      }),
    });
    assert.equal(res.status, 200);
    const json = (await res.json()) as any;
    assert.equal(json.presetLabel, "Whole-Image Subject & Scene Generation");
    assert.ok(json.recommendedStrength >= 0.85, `Expected >= 0.85, got ${json.recommendedStrength}`);
    assert.doesNotMatch(json.negativePrompt, /\b(marble|courtyard|explorer)\b/i);
  } finally {
    srv.close();
  }
});

test("POST /api/plan-scenes and /api/suggest-voice-modulation fall back cleanly when Ollama is offline", async () => {
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: makeMockFetch({ ollamaOnline: false }),
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const planRes = await fetch(`http://127.0.0.1:${port}/api/plan-scenes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ concept: "an explorer enters a glowing crystal cavern", numScenes: 3 }),
    });
    assert.equal(planRes.status, 200);
    const planJson = (await planRes.json()) as any;
    assert.equal(planJson.enhancedBy, "fallback");
    assert.equal(planJson.scenes.length, 3);

    const modRes = await fetch(`http://127.0.0.1:${port}/api/suggest-voice-modulation`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description: "feminine young character" }),
    });
    assert.equal(modRes.status, 200);
    const modJson = (await modRes.json()) as any;
    assert.equal(modJson.enhancedBy, "fallback");
    assert.ok(modJson.pitchShiftSemitones > 0);
  } finally {
    srv.close();
  }
});

test("POST /api/abort, /api/generate-video, /api/tts-generate proxy to AI worker", async () => {
  const customFetch = (async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/abort")) {
      return new Response(JSON.stringify({ aborted: true, request_id: "r1" }), { status: 200 });
    }
    if (url.endsWith("/generate-video")) {
      return new Response(
        JSON.stringify({ video_b64: "data:video/mp4;base64,MOCKMP4", num_frames: 16, seed: 42 }),
        { status: 200 }
      );
    }
    if (url.endsWith("/tts-generate")) {
      return new Response(
        JSON.stringify({ audio_b64: "data:audio/wav;base64,MOCKWAV", sample_rate: 22050 }),
        { status: 200 }
      );
    }
    return new Response("Not Found", { status: 404 });
  }) as typeof fetch;

  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: customFetch,
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const abortRes = await fetch(`http://127.0.0.1:${port}/api/abort`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ requestId: "r1" }),
    });
    assert.equal(abortRes.status, 200);
    assert.equal(((await abortRes.json()) as any).aborted, true);

    const vidRes = await fetch(`http://127.0.0.1:${port}/api/generate-video`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "golden hour coastal waves" }),
    });
    assert.equal(vidRes.status, 200);
    assert.equal(((await vidRes.json()) as any).video_b64, "data:video/mp4;base64,MOCKMP4");

    const ttsRes = await fetch(`http://127.0.0.1:${port}/api/tts-generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: "Hello world", speakerProfileId: "prof1" }),
    });
    assert.equal(ttsRes.status, 200);
    assert.equal(((await ttsRes.json()) as any).audio_b64, "data:audio/wav;base64,MOCKWAV");
  } finally {
    srv.close();
  }
});

test("M1 modular routes expose /api/stamp-blend-assist, /api/music-plan, and API routes before SPA fallback", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "gs-spa-test-"));
  fs.writeFileSync(path.join(tmpDir, "index.html"), "<html><body>SPA</body></html>", "utf8");

  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    frontendDistDir: tmpDir,
    fetchImpl: makeMockFetch({ ollamaOnline: false }),
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const blendAssistRes = await fetch(`http://127.0.0.1:${port}/api/stamp-blend-assist`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "blend portrait person into sunlit street" }),
    });
    assert.equal(blendAssistRes.status, 200);
    const blendJson = (await blendAssistRes.json()) as any;
    assert.equal(blendJson.enhancedBy, "fallback");
    assert.equal(blendJson.hasFaceHint, true);

    const musicPlanRes = await fetch(`http://127.0.0.1:${port}/api/music-plan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "dreamy synthwave night drive", mode: "auto", bpm: 118 }),
    });
    assert.equal(musicPlanRes.status, 200);
    const musicPlanJson = (await musicPlanRes.json()) as any;
    assert.equal(musicPlanJson.bpm, 118);
    assert.equal(musicPlanJson.enhancedBy, "fallback");

    // Verify modular GET routes are handled as API routes rather than falling through to SPA index.html
    const sfxRes = await fetch(`http://127.0.0.1:${port}/api/sfx-list`);
    assert.notEqual(sfxRes.status, 200);
    assert.match(sfxRes.headers.get("content-type") || "", /application\/json/i);

    const previewRes = await fetch(`http://127.0.0.1:${port}/api/video-preview/req-1`);
    assert.notEqual(previewRes.status, 200);
    assert.match(previewRes.headers.get("content-type") || "", /application\/json/i);

    const trainStatusRes = await fetch(`http://127.0.0.1:${port}/api/voice-train-status/prof-1`);
    assert.notEqual(trainStatusRes.status, 200);
    assert.match(trainStatusRes.headers.get("content-type") || "", /application\/json/i);

    // Non-API routes still fall through to SPA index.html
    const spaRes = await fetch(`http://127.0.0.1:${port}/studio`);
    assert.equal(spaRes.status, 200);
    const html = await spaRes.text();
    assert.match(html, /SPA/);
  } finally {
    srv.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
