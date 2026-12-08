import test from "node:test";
import assert from "node:assert/strict";
import { AddressInfo } from "node:net";
import { createApp } from "../src/app";
import { generateStampBlendParamsWithOllama } from "../src/ollamaBlendClient";

function makeConfig(fetchImpl: typeof fetch) {
  return {
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl,
  };
}

test("generateStampBlendParamsWithOllama calls Llama 3.2 with json/keep_alive=0, omits raw base64, strips meta-words, and enforces exact_blend on faces", async () => {
  let capturedBody: any = null;
  const fakeB64 = "data:image/png;base64,AAAABBBBCCCCDDDDEEEEFFFFGGGG";

  const mockFetch = (async (_url: RequestInfo | URL, init?: RequestInit) => {
    capturedBody = JSON.parse(String(init?.body || "{}"));
    return new Response(
      JSON.stringify({
        message: {
          content: JSON.stringify({
            presetId: "creative_adapt",
            positivePrompt:
              "stamp mask cutout portrait.png warm sunlit rim lighting, natural shadow on sidewalk, existing scene's golden glow",
            negativePrompt: "no harsh edges, cutout sticker, floating shadow, blurry",
            recommendedStrength: 0.45,
            recommendedGuidance: 7.2,
            recommendedSteps: 26,
            recommendedFeatherPx: 18,
            recommendedColorMatch: 0.66,
            reasoning: "Adjusted target image warmth around the stamp.",
          }),
        },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  }) as typeof fetch;

  const result = await generateStampBlendParamsWithOllama(
    {
      targetImageB64: fakeB64,
      sourceStampB64: fakeB64,
      prompt: "blend portrait person onto sunlit street",
      regionCoveragePct: 18.5,
      targetContext: "street-photo.png",
      stampContext: "smiling-woman.png",
    },
    { ollamaUrl: "http://127.0.0.1:11434", model: "llama3.2", fetchImpl: mockFetch }
  );

  assert.equal(capturedBody.model, "llama3.2");
  assert.equal(capturedBody.format, "json");
  assert.equal(capturedBody.keep_alive, 0);
  const serializedMessages = JSON.stringify(capturedBody.messages);
  assert.equal(serializedMessages.includes("AAAABBBBCCCCDDDDEEEEFFFFGGGG"), false);

  assert.equal(result.enhancedBy, "ollama");
  assert.equal(result.hasFaceHint, true);
  assert.equal(result.presetId, "exact_blend");
  assert.equal(result.recommendedStrength, 0.0);
  assert.equal(/\b(stamp|mask|cutout)\b/i.test(result.positivePrompt), false);
  assert.equal(/portrait\.png/i.test(result.positivePrompt), false);
  assert.equal(/\bno harsh edges\b/i.test(result.negativePrompt), false);
});

test("generateStampBlendParamsWithOllama enforces exact_blend on no-morph/preserve cues", async () => {
  const mockFetch = (async () => {
    return new Response(
      JSON.stringify({
        message: {
          content: JSON.stringify({
            presetId: "creative_adapt",
            positivePrompt: "soft ambient lighting, natural shadows on oak desk",
            negativePrompt: "harsh edge, double shadow, blurry",
            recommendedStrength: 0.4,
            recommendedGuidance: 6.8,
            recommendedSteps: 24,
            recommendedFeatherPx: 15,
            recommendedColorMatch: 0.62,
            reasoning: "Preserve object structure.",
          }),
        },
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  }) as typeof fetch;

  const res = await generateStampBlendParamsWithOllama(
    { prompt: "place ceramic mug on desk with no morph and preserve exact texture" },
    { fetchImpl: mockFetch }
  );

  assert.equal(res.enhancedBy, "ollama");
  assert.equal(res.presetId, "exact_blend");
  assert.equal(res.recommendedStrength, 0.0);
});

test("generateStampBlendParamsWithOllama falls back cleanly on network error, HTTP 500, and malformed JSON", async () => {
  const netErr = await generateStampBlendParamsWithOllama(
    { prompt: "blend brass lamp onto wooden table" },
    {
      fetchImpl: (async () => {
        throw new Error("ECONNREFUSED");
      }) as typeof fetch,
    }
  );
  assert.equal(netErr.enhancedBy, "fallback");
  assert.ok(netErr.warning?.includes("ECONNREFUSED"));

  const httpErr = await generateStampBlendParamsWithOllama(
    { prompt: "blend brass lamp onto wooden table" },
    {
      fetchImpl: (async () => new Response("Internal error", { status: 500 })) as typeof fetch,
    }
  );
  assert.equal(httpErr.enhancedBy, "fallback");
  assert.ok(httpErr.warning?.includes("500"));

  const badJson = await generateStampBlendParamsWithOllama(
    { prompt: "blend brass lamp onto wooden table" },
    {
      fetchImpl: (async () =>
        new Response(JSON.stringify({ message: { content: "{not-json" } }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })) as typeof fetch,
    }
  );
  assert.equal(badJson.enhancedBy, "fallback");
  assert.ok(badJson.warning);
});

test("POST /api/stamp-blend-assist validates prompt and handles online/offline Ollama", async () => {
  const appOnline = createApp(
    makeConfig((async (url: RequestInfo | URL) => {
      if (String(url).endsWith("/api/chat")) {
        return new Response(
          JSON.stringify({
            message: {
              content: JSON.stringify({
                presetId: "natural_harmonize",
                positivePrompt: "warm studio lighting, soft contact shadow, balanced color temperature",
                negativePrompt: "hard outline, sticker look, blurry",
                recommendedStrength: 0.2,
                recommendedGuidance: 6.5,
                recommendedSteps: 24,
                recommendedFeatherPx: 14,
                recommendedColorMatch: 0.58,
                reasoning: "Balanced lighting harmonization.",
              }),
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response("Not Found", { status: 404 });
    }) as typeof fetch)
  );

  const srvOnline = appOnline.listen(0);
  try {
    const port = (srvOnline.address() as AddressInfo).port;
    const badRes = await fetch(`http://127.0.0.1:${port}/api/stamp-blend-assist`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "   " }),
    });
    assert.equal(badRes.status, 400);

    const okRes = await fetch(`http://127.0.0.1:${port}/api/stamp-blend-assist`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "blend coffee cup onto wooden desk", regionCoveragePct: 12 }),
    });
    assert.equal(okRes.status, 200);
    const json = (await okRes.json()) as any;
    assert.equal(json.enhancedBy, "ollama");
    assert.equal(json.presetId, "natural_harmonize");
  } finally {
    srvOnline.close();
  }

  const appOffline = createApp(
    makeConfig((async () => {
      throw new Error("ECONNREFUSED");
    }) as typeof fetch)
  );
  const srvOffline = appOffline.listen(0);
  try {
    const port = (srvOffline.address() as AddressInfo).port;
    const okRes = await fetch(`http://127.0.0.1:${port}/api/stamp-blend-assist`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "blend coffee cup onto wooden desk" }),
    });
    assert.equal(okRes.status, 200);
    const json = (await okRes.json()) as any;
    assert.equal(json.enhancedBy, "fallback");
  } finally {
    srvOffline.close();
  }
});

test("POST /api/gan-refine-blend validates inputs, proxies snake_case to worker, and normalizes camelCase response", async () => {
  let forwardedUrl = "";
  let forwardedPayload: any = null;

  const app = createApp(
    makeConfig((async (url: RequestInfo | URL, init?: RequestInit) => {
      forwardedUrl = String(url);
      forwardedPayload = JSON.parse(String(init?.body || "{}"));
      return new Response(
        JSON.stringify({
          result_b64: "data:image/png;base64,REFINED_PNG",
          faces_detected: 1,
          gfpgan_applied: true,
          lama_applied: true,
          elapsed_ms: 85,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }) as typeof fetch)
  );

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const badRes = await fetch(`http://127.0.0.1:${port}/api/gan-refine-blend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targetImageB64: "a", blendedImageB64: "" }),
    });
    assert.equal(badRes.status, 400);

    const okRes = await fetch(`http://127.0.0.1:${port}/api/gan-refine-blend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        targetImageB64: "data:image/png;base64,TARGET",
        blendedImageB64: "data:image/png;base64,BLENDED",
        maskB64: "data:image/png;base64,MASK",
        featherPx: 16,
        runGfpgan: true,
        runLamaEdge: true,
        edgeBandPx: 8,
        colorMatchStrength: 0.42,
      }),
    });
    assert.equal(okRes.status, 200);
    assert.ok(forwardedUrl.endsWith("/gan-refine-blend"));
    assert.equal(forwardedPayload.target_image_b64, "data:image/png;base64,TARGET");
    assert.equal(forwardedPayload.blended_image_b64, "data:image/png;base64,BLENDED");
    assert.equal(forwardedPayload.mask_b64, "data:image/png;base64,MASK");
    assert.equal(forwardedPayload.feather_px, 16);
    assert.equal(forwardedPayload.run_gfpgan, true);
    assert.equal(forwardedPayload.run_lama_edge, true);
    assert.equal(forwardedPayload.edge_band_px, 8);
    assert.equal(forwardedPayload.color_match_strength, 0.42);

    const json = (await okRes.json()) as any;
    assert.equal(json.resultB64, "data:image/png;base64,REFINED_PNG");
    assert.equal(json.result_b64, "data:image/png;base64,REFINED_PNG");
    assert.equal(json.facesDetected, 1);
    assert.equal(json.gfpganApplied, true);
    assert.equal(json.lamaApplied, true);
    assert.equal(json.elapsedMs, 85);
  } finally {
    srv.close();
  }
});

test("POST /api/gan-refine-blend propagates worker 4xx/5xx errors and handles network failure or empty result with 502", async () => {
  const app400 = createApp(
    makeConfig((async () =>
      new Response(JSON.stringify({ detail: "Selection mask is empty." }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      })) as typeof fetch)
  );
  const srv400 = app400.listen(0);
  try {
    const port = (srv400.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/gan-refine-blend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targetImageB64: "t", blendedImageB64: "b", maskB64: "m" }),
    });
    assert.equal(res.status, 400);
    const json = (await res.json()) as any;
    assert.equal(json.error, "Selection mask is empty.");
  } finally {
    srv400.close();
  }

  const appEmpty = createApp(
    makeConfig((async () =>
      new Response(JSON.stringify({ result_b64: "" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })) as typeof fetch)
  );
  const srvEmpty = appEmpty.listen(0);
  try {
    const port = (srvEmpty.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/gan-refine-blend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targetImageB64: "t", blendedImageB64: "b", maskB64: "m" }),
    });
    assert.equal(res.status, 502);
  } finally {
    srvEmpty.close();
  }

  const appDown = createApp(
    makeConfig((async () => {
      throw new Error("ECONNREFUSED");
    }) as typeof fetch)
  );
  const srvDown = appDown.listen(0);
  try {
    const port = (srvDown.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/gan-refine-blend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ targetImageB64: "t", blendedImageB64: "b", maskB64: "m" }),
    });
    assert.equal(res.status, 502);
    const json = (await res.json()) as any;
    assert.ok(json.error.includes("Python AI worker"));
  } finally {
    srvDown.close();
  }
});

test("generateStampBlendParamsWithOllama handles padded and prose-wrapped markdown-fenced JSON", async () => {
  const payloadJson = JSON.stringify({
    presetId: "natural_harmonize",
    positivePrompt: "soft overcast daylight, subtle contact shadow on stone bench",
    negativePrompt: "hard cutout edge, sticker glare, blurry",
    recommendedStrength: 0.21,
    recommendedGuidance: 6.7,
    recommendedSteps: 25,
    recommendedFeatherPx: 15,
    recommendedColorMatch: 0.62,
    reasoning: "Matched ambient light and subtle contact shadow.",
  });

  const paddedRes = await generateStampBlendParamsWithOllama(
    { prompt: "blend ceramic vase onto stone bench" },
    {
      fetchImpl: (async () =>
        new Response(
          JSON.stringify({
            message: { content: `  \n\`\`\`json\n${payloadJson}\n\`\`\`\n  ` },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )) as typeof fetch,
    }
  );
  assert.equal(paddedRes.enhancedBy, "ollama");
  assert.equal(paddedRes.presetId, "natural_harmonize");
  assert.equal(paddedRes.recommendedStrength, 0.21);

  const proseRes = await generateStampBlendParamsWithOllama(
    { prompt: "blend ceramic vase onto stone bench" },
    {
      fetchImpl: (async () =>
        new Response(
          JSON.stringify({
            message: {
              content: `Here are the recommended blend settings:\n\`\`\`json\n${payloadJson}\n\`\`\`\nLet me know if you want adjustments.`,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )) as typeof fetch,
    }
  );
  assert.equal(proseRes.enhancedBy, "ollama");
  assert.equal(proseRes.presetId, "natural_harmonize");
  assert.equal(proseRes.recommendedSteps, 25);
});

test("generateStampBlendParamsWithOllama falls back to inferred defaults when numeric fields are null, empty, or boolean", async () => {
  const res = await generateStampBlendParamsWithOllama(
    { prompt: "blend brass lamp onto wooden table" },
    {
      fetchImpl: (async () =>
        new Response(
          JSON.stringify({
            message: {
              content: JSON.stringify({
                presetId: "natural_harmonize",
                positivePrompt: "warm indoor lamp glow, soft tabletop shadow",
                negativePrompt: "hard outline, sticker look, blurry",
                recommendedStrength: null,
                recommendedGuidance: "",
                recommendedSteps: false,
                recommendedFeatherPx: null,
                recommendedColorMatch: "   ",
                reasoning: "Fallback numeric defaults check.",
              }),
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )) as typeof fetch,
    }
  );

  assert.equal(res.enhancedBy, "ollama");
  assert.equal(res.presetId, "natural_harmonize");
  assert.equal(res.recommendedStrength, 0.18);
  assert.equal(res.recommendedGuidance, 6.5);
  assert.equal(res.recommendedSteps, 24);
  assert.equal(res.recommendedFeatherPx, 14);
  assert.equal(res.recommendedColorMatch, 0.6);
});
