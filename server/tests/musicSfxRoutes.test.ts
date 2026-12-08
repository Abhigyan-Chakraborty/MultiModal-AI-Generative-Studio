import test from "node:test";
import assert from "node:assert/strict";
import { AddressInfo } from "node:net";
import { createApp } from "../src/app";

const EXPECTED_SFX_IDS = [
  "rain",
  "birds",
  "dog_barking",
  "cat_meowing",
  "ocean_waves",
  "city_traffic",
  "forest_ambience",
  "wind",
  "thunder",
  "campfire_crackling",
];

interface MockTracker {
  ollamaRequests: Array<{ url: string; body: Record<string, unknown> }>;
  workerRequests: Array<{ url: string; method: string; body?: Record<string, unknown> }>;
}

function makeMockFetch(options: {
  ollamaOnline?: boolean;
  ollamaMalformedJson?: boolean;
  workerOnline?: boolean;
} = {}): { fetchImpl: typeof fetch; tracker: MockTracker } {
  const tracker: MockTracker = { ollamaRequests: [], workerRequests: [] };
  const ollamaOnline = options.ollamaOnline ?? true;
  const workerOnline = options.workerOnline ?? true;

  const fetchImpl = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = (init?.method || "GET").toUpperCase();
    const bodyObj = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : undefined;

    if (url.endsWith("/api/chat")) {
      tracker.ollamaRequests.push({ url, body: bodyObj ?? {} });
      if (!ollamaOnline) {
        throw new Error("ECONNREFUSED");
      }
      if (options.ollamaMalformedJson) {
        return new Response(
          JSON.stringify({ message: { content: "not-valid-json{{{" } }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      const wrappedJson =
        "```json\n" +
        JSON.stringify({
          title: "Velvet Twilight Echoes",
          lyrics: "[Verse 1]\nPurple clouds drift overhead,\n[Chorus]\nEvery starlight note is led.",
          bpm: 118,
          musicalKey: "D Minor",
          genre: "Synthwave",
          instrumentPrompt: "Synthwave 118 BPM D Minor warm Juno pads crisp snare",
          vocalStyle: "warm expressive studio vocal",
        }) +
        "\n```";
      return new Response(
        JSON.stringify({ message: { content: wrappedJson } }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    tracker.workerRequests.push({ url, method, body: bodyObj });
    if (!workerOnline) {
      throw new Error("Worker ECONNREFUSED");
    }

    if (url.endsWith("/sfx-list")) {
      return new Response(
        JSON.stringify({
          items: EXPECTED_SFX_IDS.map((id) => ({
            id,
            label: id.replace(/_/g, " "),
            filename: `${id}.wav`,
            duration_sec: 5.0,
            sample_rate: 24000,
            cached: true,
          })),
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.includes("/sfx/")) {
      const id = url.split("/sfx/").pop() || "";
      if (!EXPECTED_SFX_IDS.includes(id)) {
        return new Response(JSON.stringify({ detail: `Unknown SFX id '${id}'` }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          id,
          label: id.replace(/_/g, " "),
          audio_b64: "data:audio/wav;base64,UklGRiQAAABXQVZF",
          sample_rate: 24000,
          duration_sec: 5.0,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.endsWith("/music-generate")) {
      const variant = String(bodyObj?.variant || "instrumental");
      const mode = String(bodyObj?.mode || "auto");
      return new Response(
        JSON.stringify({
          job_id: "music_mock123",
          status: "done",
          variant,
          mode,
          audio_b64: "data:audio/wav;base64,UklGRiQAAABXQVZF",
          instrumental_b64: "data:audio/wav;base64,UklGRiQAAABXQVZF",
          vocal_b64: variant === "full_song" ? "data:audio/wav;base64,UklGRiQAAABXQVZF" : null,
          duration_sec: Number(bodyObj?.duration_sec || 12),
          sample_rate: 32000,
          engine: "procedural-synth",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.includes("/music-status/")) {
      const jobId = url.split("/music-status/").pop() || "";
      return new Response(
        JSON.stringify({
          job_id: jobId,
          status: "done",
          progress: 1.0,
          stage: "done",
          variant: "full_song",
          audio_b64: "data:audio/wav;base64,UklGRiQAAABXQVZF",
          error: null,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    return new Response("Not Found", { status: 404 });
  }) as typeof fetch;

  return { fetchImpl, tracker };
}

test("GET /api/sfx-list proxies /sfx-list and returns all 10 items", async () => {
  const { fetchImpl } = makeMockFetch();
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl,
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/sfx-list`);
    assert.equal(res.status, 200);
    const json = (await res.json()) as { items: Array<{ id: string; cached: boolean }> };
    assert.equal(json.items.length, 10);
    assert.deepEqual(
      json.items.map((i) => i.id),
      EXPECTED_SFX_IDS
    );
    assert.ok(json.items.every((i) => i.cached === true));
  } finally {
    srv.close();
  }
});

test("GET /api/sfx/:id proxies valid ID, propagates 404, validates ID, and returns 502 if worker down", async () => {
  const { fetchImpl } = makeMockFetch({ workerOnline: true });
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl,
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const okRes = await fetch(`http://127.0.0.1:${port}/api/sfx/thunder`);
    assert.equal(okRes.status, 200);
    const okJson = (await okRes.json()) as any;
    assert.equal(okJson.id, "thunder");
    assert.match(okJson.audio_b64, /^data:audio\/wav;base64,/);

    const notFoundRes = await fetch(`http://127.0.0.1:${port}/api/sfx/nonexistent_sound`);
    assert.equal(notFoundRes.status, 404);

    const badIdRes = await fetch(`http://127.0.0.1:${port}/api/sfx/bad%20id!`);
    assert.equal(badIdRes.status, 400);
  } finally {
    srv.close();
  }

  const downMock = makeMockFetch({ workerOnline: false });
  const appDown = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl: downMock.fetchImpl,
  });
  const srvDown = appDown.listen(0);
  try {
    const port = (srvDown.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/sfx/rain`);
    assert.equal(res.status, 502);
  } finally {
    srvDown.close();
  }
});

test("POST /api/music-plan calls Ollama with keep_alive=0, honors modes, and falls back cleanly", async () => {
  const { fetchImpl, tracker } = makeMockFetch({ ollamaOnline: true });
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl,
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const emptyRes = await fetch(`http://127.0.0.1:${port}/api/music-plan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "   " }),
    });
    assert.equal(emptyRes.status, 400);

    // Auto mode
    const autoRes = await fetch(`http://127.0.0.1:${port}/api/music-plan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "neon twilight skyline", mode: "auto" }),
    });
    assert.equal(autoRes.status, 200);
    const autoJson = (await autoRes.json()) as any;
    assert.equal(autoJson.enhancedBy, "ollama");
    assert.equal(autoJson.title, "Velvet Twilight Echoes");
    assert.equal(autoJson.bpm, 118);

    // Check keep_alive: 0 and format: "json"
    assert.equal(tracker.ollamaRequests.length, 1);
    assert.equal(tracker.ollamaRequests[0].body.keep_alive, 0);
    assert.equal(tracker.ollamaRequests[0].body.format, "json");

    // Manual mode preserves explicit user constraints
    const manualRes = await fetch(`http://127.0.0.1:${port}/api/music-plan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: "campfire ballad",
        mode: "manual",
        bpm: 92,
        musicalKey: "G Major",
        genre: "Acoustic Folk",
        lyrics: "[Verse 1]\nCustom user lyrics stay intact.",
      }),
    });
    assert.equal(manualRes.status, 200);
    const manualJson = (await manualRes.json()) as any;
    assert.equal(manualJson.enhancedBy, "ollama");
    assert.equal(manualJson.bpm, 92);
    assert.equal(manualJson.musicalKey, "G Major");
    assert.equal(manualJson.genre, "Acoustic Folk");
    assert.equal(manualJson.lyrics, "[Verse 1]\nCustom user lyrics stay intact.");
  } finally {
    srv.close();
  }

  // Fallback when Ollama is offline or malformed
  for (const cfg of [{ ollamaOnline: false }, { ollamaOnline: true, ollamaMalformedJson: true }]) {
    const fbMock = makeMockFetch(cfg);
    const fbApp = createApp({
      ollamaUrl: "http://127.0.0.1:11434",
      ollamaModel: "llama3.2",
      aiWorkerUrl: "http://127.0.0.1:8000",
      aiWorkerTimeoutMs: 10000,
      maxPayloadMb: 50,
      fetchImpl: fbMock.fetchImpl,
    });
    const fbSrv = fbApp.listen(0);
    try {
      const port = (fbSrv.address() as AddressInfo).port;
      const res = await fetch(`http://127.0.0.1:${port}/api/music-plan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: "retro synthwave drive", mode: "hybrid", bpm: 124 }),
      });
      assert.equal(res.status, 200);
      const json = (await res.json()) as any;
      assert.equal(json.enhancedBy, "fallback");
      assert.equal(json.bpm, 124);
      assert.match(json.instrumentPrompt, /124 BPM/i);
    } finally {
      fbSrv.close();
    }
  }
});

test("POST /api/music-generate validates input, normalizes camelCase->snake_case, and GET /api/music-status/:jobId proxies", async () => {
  const { fetchImpl, tracker } = makeMockFetch();
  const app = createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl,
  });

  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const badMode = await fetch(`http://127.0.0.1:${port}/api/music-generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "bogus", variant: "karaoke", prompt: "test" }),
    });
    assert.equal(badMode.status, 400);

    const badVariant = await fetch(`http://127.0.0.1:${port}/api/music-generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "auto", variant: "remix", prompt: "test" }),
    });
    assert.equal(badVariant.status, 400);

    const emptyPrompt = await fetch(`http://127.0.0.1:${port}/api/music-generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "auto", variant: "instrumental", prompt: "   " }),
    });
    assert.equal(emptyPrompt.status, 400);

    for (const variant of ["karaoke", "full_song", "instrumental"] as const) {
      const genRes = await fetch(`http://127.0.0.1:${port}/api/music-generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "hybrid",
          variant,
          prompt: "upbeat purple synth track",
          lyrics: "Dancing under purple stars",
          bpm: 120,
          musicalKey: "A Minor",
          genre: "Synthwave",
          voiceProfileId: "prof_abc",
          durationSec: 10,
        }),
      });
      assert.equal(genRes.status, 200);
      const genJson = (await genRes.json()) as any;
      assert.equal(genJson.variant, variant);
      assert.equal(genJson.status, "done");
      if (variant === "full_song") {
        assert.ok(genJson.vocal_b64);
      } else {
        assert.equal(genJson.vocal_b64, null);
      }
    }

    const genCalls = tracker.workerRequests.filter((r) => r.url.endsWith("/music-generate"));
    assert.equal(genCalls.length, 3);
    assert.equal(genCalls[0].body?.musical_key, "A Minor");
    assert.equal(genCalls[0].body?.voice_profile_id, "prof_abc");
    assert.equal(genCalls[0].body?.duration_sec, 10);

    const statusRes = await fetch(`http://127.0.0.1:${port}/api/music-status/music_mock123`);
    assert.equal(statusRes.status, 200);
    const statusJson = (await statusRes.json()) as any;
    assert.equal(statusJson.job_id, "music_mock123");
    assert.equal(statusJson.status, "done");
    assert.equal(statusJson.progress, 1.0);
    assert.match(statusJson.audio_b64, /^data:audio\/wav;base64,/);
  } finally {
    srv.close();
  }
});
