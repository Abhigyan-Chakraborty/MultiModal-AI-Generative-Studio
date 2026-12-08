import test from "node:test";
import assert from "node:assert/strict";
import { AddressInfo } from "node:net";
import { createApp } from "../src/app";

test("POST /api/generate-video validates prompt and forwards M4 16-frame 2s@8fps defaults", async () => {
  let capturedUrl = "";
  let capturedBody: any = null;

  const customFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    capturedUrl = String(input);
    if (init?.body) {
      capturedBody = JSON.parse(String(init.body));
    }
    return new Response(
      JSON.stringify({
        video_b64: "data:video/mp4;base64,MOCKMP4",
        first_frame_b64: "data:image/png;base64,MOCKPNG",
        num_frames: 16,
        fps: 8,
        duration_sec: 2.0,
        compiled_backend: "aot_eager",
        cache_hit: false,
        seed: 42,
        elapsed_ms: 120,
        request_id: "req-m4-1",
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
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

    const badRes = await fetch(`http://127.0.0.1:${port}/api/generate-video`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: "   " }),
    });
    assert.equal(badRes.status, 400);

    const res = await fetch(`http://127.0.0.1:${port}/api/generate-video`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: "calm ocean sunset with gentle waves",
        requestId: "req-m4-1",
      }),
    });
    assert.equal(res.status, 200);
    assert.ok(capturedUrl.endsWith("/generate-video"));
    assert.equal(capturedBody.num_frames, 16);
    assert.equal(capturedBody.fps, 8);
    assert.equal(capturedBody.duration_sec, 2);
    assert.equal(capturedBody.request_id, "req-m4-1");

    const json = (await res.json()) as any;
    assert.equal(json.video_b64, "data:video/mp4;base64,MOCKMP4");
    assert.equal(json.first_frame_b64, "data:image/png;base64,MOCKPNG");
    assert.equal(json.compiled_backend, "aot_eager");
    assert.equal(json.cache_hit, false);
    assert.equal(json.request_id, "req-m4-1");
  } finally {
    srv.close();
  }
});

test("GET /api/video-preview/:requestId proxies progressive preview status and handles 404", async () => {
  const customFetch = (async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/video-preview/req-active")) {
      return new Response(
        JSON.stringify({
          request_id: "req-active",
          status: "generating",
          first_frame_b64: "data:image/png;base64,FIRSTFRAME",
          progress: 0.35,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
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

    const okRes = await fetch(`http://127.0.0.1:${port}/api/video-preview/req-active`);
    assert.equal(okRes.status, 200);
    const okJson = (await okRes.json()) as any;
    assert.equal(okJson.request_id, "req-active");
    assert.equal(okJson.status, "generating");
    assert.equal(okJson.first_frame_b64, "data:image/png;base64,FIRSTFRAME");
    assert.equal(okJson.progress, 0.35);

    const notFoundRes = await fetch(`http://127.0.0.1:${port}/api/video-preview/req-missing`);
    assert.equal(notFoundRes.status, 404);
  } finally {
    srv.close();
  }
});

test("POST /api/concatenate-videos supports both M4 rich scenes and legacy sceneVideosB64", async () => {
  const capturedBodies: any[] = [];

  const customFetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.body) {
      capturedBodies.push(JSON.parse(String(init.body)));
    }
    return new Response(
      JSON.stringify({
        video_b64: "data:video/mp4;base64,FINALMP4",
        elapsed_ms: 210,
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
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

    const emptyRes = await fetch(`http://127.0.0.1:${port}/api/concatenate-videos`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert.equal(emptyRes.status, 400);

    // 1. Legacy sceneVideosB64 call
    const legacyRes = await fetch(`http://127.0.0.1:${port}/api/concatenate-videos`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sceneVideosB64: ["data:video/mp4;base64,SCENE1"],
        audioB64: "data:audio/wav;base64,AUDIO1",
      }),
    });
    assert.equal(legacyRes.status, 200);
    assert.deepEqual(capturedBodies[0], {
      scene_videos_b64: ["data:video/mp4;base64,SCENE1"],
      audio_b64: "data:audio/wav;base64,AUDIO1",
    });

    // 2. Rich M4 scenes payload with characterLines, sfxLayers, transition, musicB64
    const richRes = await fetch(`http://127.0.0.1:${port}/api/concatenate-videos`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenes: [
          {
            videoB64: "data:video/mp4;base64,SCENE_A",
            characterLines: [
              {
                characterName: "Person A",
                profileId: "prof-a",
                text: "Look at the ocean waves.",
              },
              {
                characterName: "Person B",
                profileId: "prof-b",
                text: "The sunrise is peaceful.",
                audioB64: "data:audio/wav;base64,LINE_B",
              },
            ],
            sfxLayers: [{ sfxId: "birds", volume: 0.4 }],
            transition: "crossfade",
          },
          {
            videoB64: "data:video/mp4;base64,SCENE_B",
            sfxLayers: [{ sfxId: "rain", volume: 0.6 }],
            transition: "fade",
          },
        ],
        musicB64: "data:audio/wav;base64,MUSIC",
        musicVolume: 0.25,
        transitionSec: 0.4,
      }),
    });
    assert.equal(richRes.status, 200);
    const richJson = (await richRes.json()) as any;
    assert.equal(richJson.video_b64, "data:video/mp4;base64,FINALMP4");

    const forwarded = capturedBodies[1];
    assert.equal(forwarded.scenes.length, 2);
    assert.deepEqual(forwarded.scene_videos_b64, [
      "data:video/mp4;base64,SCENE_A",
      "data:video/mp4;base64,SCENE_B",
    ]);
    assert.equal(forwarded.scenes[0].transition, "crossfade");
    assert.equal(forwarded.scenes[0].character_lines[0].character_name, "Person A");
    assert.equal(forwarded.scenes[0].character_lines[0].profile_id, "prof-a");
    assert.equal(forwarded.scenes[0].character_lines[1].audio_b64, "data:audio/wav;base64,LINE_B");
    assert.deepEqual(forwarded.scenes[0].sfx_layers, [{ sfx_id: "birds", volume: 0.4 }]);
    assert.equal(forwarded.scenes[1].transition, "fade");
    assert.equal(forwarded.music_b64, "data:audio/wav;base64,MUSIC");
    assert.equal(forwarded.music_volume, 0.25);
    assert.equal(forwarded.transition_sec, 0.4);

    // 3. Clamps musicVolume to [0, 2], transitionSec to [0, 3], and trims/filters empty sfxId values
    const clampedRes = await fetch(`http://127.0.0.1:${port}/api/concatenate-videos`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenes: [
          {
            videoB64: "data:video/mp4;base64,SCENE_CLAMP",
            sfxLayers: [
              { sfxId: "   ", volume: 0.7 },
              { sfxId: " birds ", volume: 5 },
              { sfxId: "rain", volume: -2 },
            ],
            transition: "cut",
          },
        ],
        musicB64: "data:audio/wav;base64,MUSIC2",
        musicVolume: 5,
        transitionSec: 9.5,
      }),
    });
    assert.equal(clampedRes.status, 200);
    const clampedFwd = capturedBodies[2];
    assert.equal(clampedFwd.music_volume, 2);
    assert.equal(clampedFwd.transition_sec, 3);
    assert.deepEqual(clampedFwd.scenes[0].sfx_layers, [
      { sfx_id: "birds", volume: 2 },
      { sfx_id: "rain", volume: 0 },
    ]);

    const lowerClampRes = await fetch(`http://127.0.0.1:${port}/api/concatenate-videos`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenes: [{ videoB64: "data:video/mp4;base64,SCENE_LOW" }],
        musicVolume: -1.5,
        transitionSec: -0.4,
      }),
    });
    assert.equal(lowerClampRes.status, 200);
    assert.equal(capturedBodies[3].music_volume, 0);
    assert.equal(capturedBodies[3].transition_sec, 0);
  } finally {
    srv.close();
  }
});
