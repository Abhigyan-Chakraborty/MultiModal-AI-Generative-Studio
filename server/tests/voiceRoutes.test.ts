import test from "node:test";
import assert from "node:assert/strict";
import { AddressInfo } from "node:net";
import { createApp } from "../src/app";

interface RecordedWorkerCall {
  url: string;
  method: string;
  body: any;
}

function makeVoiceWorkerFetch(options: {
  workerDown?: boolean;
  notFoundProfileId?: string;
} = {}): { fetchImpl: typeof fetch; calls: RecordedWorkerCall[] } {
  const calls: RecordedWorkerCall[] = [];

  const fetchImpl = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = (init?.method || "GET").toUpperCase();
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ url, method, body });

    if (options.workerDown) {
      throw new Error("ECONNREFUSED");
    }

    if (url.endsWith("/voice-train") && method === "POST") {
      if (options.notFoundProfileId && body?.profile_id === options.notFoundProfileId) {
        return new Response(JSON.stringify({ detail: "Voice profile not found" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          job_id: "job-1234",
          profile_id: body?.profile_id,
          status: "training",
          epochs: body?.epochs ?? 10,
          learning_rate: body?.learning_rate ?? 0.0005,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.includes("/voice-train-status/") && method === "GET") {
      const pid = decodeURIComponent(url.split("/voice-train-status/")[1]);
      if (options.notFoundProfileId && pid === options.notFoundProfileId) {
        return new Response(JSON.stringify({ detail: "Voice profile not found" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          profile_id: pid,
          status: "done",
          current_epoch: 8,
          total_epochs: 8,
          loss_history: [0.42, 0.34, 0.27, 0.21, 0.16, 0.12, 0.09, 0.07],
          best_loss: 0.07,
          learning_rate: 0.0005,
          similarity_score: 92.4,
          model_path: `ai-worker/voice_profiles/${pid}.cond.pt`,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.endsWith("/voice-evaluate") && method === "POST") {
      if (options.notFoundProfileId && body?.profile_id === options.notFoundProfileId) {
        return new Response(JSON.stringify({ detail: "Voice profile not found" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          profile_id: body?.profile_id,
          similarity_score: 92.4,
          raw_cosine: 0.924,
          tier: "excellent",
          badge: "92% — 🟢 Excellent",
          original_audio_b64: "data:audio/wav;base64,UklGRg==",
          synthesized_audio_b64: "data:audio/wav;base64,UklGRg==",
          recommendation: "accept",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.includes("/voice-profiles/") && url.endsWith("/audio") && method === "GET") {
      const parts = url.split("/voice-profiles/")[1];
      const pid = decodeURIComponent(parts.replace(/\/audio$/, ""));
      if (options.notFoundProfileId && pid === options.notFoundProfileId) {
        return new Response(JSON.stringify({ detail: "Voice profile not found" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          profile_id: pid,
          audio_b64: "data:audio/wav;base64,UklGRg==",
          sample_rate: 22050,
          duration_sec: 1.5,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.includes("/voice-profiles/") && url.endsWith("/approve") && method === "POST") {
      const parts = url.split("/voice-profiles/")[1];
      const pid = decodeURIComponent(parts.replace(/\/approve$/, ""));
      if (options.notFoundProfileId && pid === options.notFoundProfileId) {
        return new Response(JSON.stringify({ detail: "Voice profile not found" }), {
          status: 404,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          profile_id: pid,
          approved: true,
          cond_size_bytes: 1_250_000,
          is_heavyweight: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.endsWith("/voice-profiles/prune") && method === "POST") {
      return new Response(
        JSON.stringify({
          pruned_ids: ["weak-prof"],
          kept_ids: ["prof-1"],
          pruned_count: 1,
          freed_bytes: 512_000,
          min_similarity: body?.min_similarity ?? 0.72,
          delete_unapproved: Boolean(body?.delete_unapproved ?? false),
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    if (url.includes("/voice-profiles/") && method === "PUT") {
      return new Response(JSON.stringify({ ok: true, id: "prof-1", name: body?.name }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (url.includes("/voice-profiles/") && method === "DELETE") {
      return new Response(JSON.stringify({ ok: true, id: "prof-1" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    return new Response("Not Found", { status: 404 });
  }) as typeof fetch;

  return { fetchImpl, calls };
}

function makeTestApp(fetchImpl: typeof fetch) {
  return createApp({
    ollamaUrl: "http://127.0.0.1:11434",
    ollamaModel: "llama3.2",
    aiWorkerUrl: "http://127.0.0.1:8000",
    aiWorkerTimeoutMs: 10000,
    maxPayloadMb: 50,
    fetchImpl,
  });
}

test("POST /api/voice-train validates profileId and forwards camelCase & snake_case payloads", async () => {
  const { fetchImpl, calls } = makeVoiceWorkerFetch();
  const app = makeTestApp(fetchImpl);
  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const badRes = await fetch(`http://127.0.0.1:${port}/api/voice-train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ epochs: 10 }),
    });
    assert.equal(badRes.status, 400);

    const okCamel = await fetch(`http://127.0.0.1:${port}/api/voice-train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        profileId: "prof-1",
        epochs: 12,
        learningRate: 0.0003,
        additionalSamplesB64: ["data:audio/wav;base64,AAA"],
      }),
    });
    assert.equal(okCamel.status, 200);
    const camelJson = (await okCamel.json()) as any;
    assert.equal(camelJson.status, "training");
    assert.equal(camelJson.epochs, 12);
    assert.equal(calls[0].body.profile_id, "prof-1");
    assert.equal(calls[0].body.learning_rate, 0.0003);
    assert.deepEqual(calls[0].body.additional_samples_b64, ["data:audio/wav;base64,AAA"]);

    const okSnake = await fetch(`http://127.0.0.1:${port}/api/voice-train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        profile_id: "prof-2",
        epochs: 6,
        learning_rate: 0.0002,
      }),
    });
    assert.equal(okSnake.status, 200);
    assert.equal(calls[1].body.profile_id, "prof-2");
    assert.equal(calls[1].body.learning_rate, 0.0002);
  } finally {
    srv.close();
  }
});

test("GET /api/voice-train-status/:profileId proxies training telemetry", async () => {
  const { fetchImpl } = makeVoiceWorkerFetch();
  const app = makeTestApp(fetchImpl);
  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/voice-train-status/prof-1`);
    assert.equal(res.status, 200);
    const json = (await res.json()) as any;
    assert.equal(json.profile_id, "prof-1");
    assert.equal(json.status, "done");
    assert.equal(json.current_epoch, 8);
    assert.equal(json.loss_history.length, 8);
    assert.equal(json.best_loss, 0.07);
    assert.equal(json.similarity_score, 92.4);
  } finally {
    srv.close();
  }
});

test("POST /api/voice-evaluate validates profileId and proxies similarity evaluation", async () => {
  const { fetchImpl, calls } = makeVoiceWorkerFetch();
  const app = makeTestApp(fetchImpl);
  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const badRes = await fetch(`http://127.0.0.1:${port}/api/voice-evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ testText: "Hello" }),
    });
    assert.equal(badRes.status, 400);

    const okRes = await fetch(`http://127.0.0.1:${port}/api/voice-evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        profileId: "prof-1",
        testText: "Adversarial check phrase",
        iteration: 2,
      }),
    });
    assert.equal(okRes.status, 200);
    const json = (await okRes.json()) as any;
    assert.equal(json.tier, "excellent");
    assert.equal(json.recommendation, "accept");
    assert.match(json.badge, /92%/);
    assert.equal(calls[0].body.profile_id, "prof-1");
    assert.equal(calls[0].body.test_text, "Adversarial check phrase");
    assert.equal(calls[0].body.iteration, 2);
  } finally {
    srv.close();
  }
});

test("GET /api/voice-profiles/:profileId/audio streams original profile WAV", async () => {
  const { fetchImpl } = makeVoiceWorkerFetch();
  const app = makeTestApp(fetchImpl);
  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/prof-1/audio`);
    assert.equal(res.status, 200);
    const json = (await res.json()) as any;
    assert.equal(json.profile_id, "prof-1");
    assert.equal(json.sample_rate, 22050);
    assert.equal(json.duration_sec, 1.5);
    assert.match(json.audio_b64, /^data:audio\/wav;base64,/);
  } finally {
    srv.close();
  }
});

test("Voice routes handle profile rename/delete and 404/502 worker error propagation", async () => {
  const { fetchImpl } = makeVoiceWorkerFetch({ notFoundProfileId: "missing-prof" });
  const app = makeTestApp(fetchImpl);
  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const badRename = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/prof-1`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert.equal(badRename.status, 400);

    const okRename = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/prof-1`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: "Updated Speaker" }),
    });
    assert.equal(okRename.status, 200);

    const okDel = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/prof-1`, {
      method: "DELETE",
    });
    assert.equal(okDel.status, 200);

    const notFoundAudio = await fetch(
      `http://127.0.0.1:${port}/api/voice-profiles/missing-prof/audio`
    );
    assert.equal(notFoundAudio.status, 404);
  } finally {
    srv.close();
  }

  // Worker offline -> 502
  const { fetchImpl: downFetch } = makeVoiceWorkerFetch({ workerDown: true });
  const downApp = makeTestApp(downFetch);
  const downSrv = downApp.listen(0);
  try {
    const port = (downSrv.address() as AddressInfo).port;
    const res = await fetch(`http://127.0.0.1:${port}/api/voice-train-status/prof-1`);
    assert.equal(res.status, 502);
  } finally {
    downSrv.close();
  }
});

test("Voice routes reject path-traversal profileId payloads with 400", async () => {
  const { fetchImpl, calls } = makeVoiceWorkerFetch();
  const app = makeTestApp(fetchImpl);
  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const badTrain = await fetch(`http://127.0.0.1:${port}/api/voice-train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profileId: "../outside_secret" }),
    });
    assert.equal(badTrain.status, 400);

    const badEval = await fetch(`http://127.0.0.1:${port}/api/voice-evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profileId: "..\\outside_secret" }),
    });
    assert.equal(badEval.status, 400);

    const badStatus = await fetch(
      `http://127.0.0.1:${port}/api/voice-train-status/${encodeURIComponent("../outside_secret")}`
    );
    assert.equal(badStatus.status, 400);

    const badAudio = await fetch(
      `http://127.0.0.1:${port}/api/voice-profiles/${encodeURIComponent("..\\outside_secret")}/audio`
    );
    assert.equal(badAudio.status, 400);

    // Ensure none of the traversal payloads were forwarded to the worker
    assert.equal(calls.length, 0);
  } finally {
    srv.close();
  }
});

test("POST /api/voice-profiles/:profileId/approve validates profileId and proxies valid requests", async () => {
  const { fetchImpl, calls } = makeVoiceWorkerFetch({ notFoundProfileId: "missing-prof" });
  const app = makeTestApp(fetchImpl);
  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const badApprove = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/bad..id/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert.equal(badApprove.status, 400);
    const badJson = (await badApprove.json()) as any;
    assert.equal(badJson.error, "Valid profileId is required.");
    assert.equal(calls.length, 0);

    const missingApprove = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/missing-prof/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert.equal(missingApprove.status, 404);

    const okApprove = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/prof-1/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert.equal(okApprove.status, 200);
    const okJson = (await okApprove.json()) as any;
    assert.equal(okJson.profile_id, "prof-1");
    assert.equal(okJson.approved, true);
    assert.equal(calls[calls.length - 1].url.endsWith("/voice-profiles/prof-1/approve"), true);
  } finally {
    srv.close();
  }
});

test("POST /api/voice-profiles/prune validates minSimilarity in [0, 1] and forwards valid payloads", async () => {
  const { fetchImpl, calls } = makeVoiceWorkerFetch();
  const app = makeTestApp(fetchImpl);
  const srv = app.listen(0);
  try {
    const port = (srv.address() as AddressInfo).port;

    const invalidPayloads = [
      { minSimilarity: 2.0 },
      { minSimilarity: -0.1 },
      { min_similarity: "NaN" },
      { minSimilarity: "not-a-number" },
      { minSimilarity: null },
      { minSimilarity: true },
      { minSimilarity: "" },
    ];
    for (const payload of invalidPayloads) {
      const badRes = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/prune`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      assert.equal(badRes.status, 400, `Expected 400 for payload ${JSON.stringify(payload)}`);
      const badJson = (await badRes.json()) as any;
      assert.equal(badJson.error, "minSimilarity must be a finite number between 0 and 1.");
    }
    assert.equal(calls.length, 0);

    const okDefault = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/prune`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    assert.equal(okDefault.status, 200);
    assert.equal(calls[0].body.min_similarity, 0.72);
    assert.equal(calls[0].body.delete_unapproved, false);

    const okCustom = await fetch(`http://127.0.0.1:${port}/api/voice-profiles/prune`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ minSimilarity: 0.85, deleteUnapproved: true }),
    });
    assert.equal(okCustom.status, 200);
    const okJson = (await okCustom.json()) as any;
    assert.equal(okJson.pruned_count, 1);
    assert.equal(calls[1].body.min_similarity, 0.85);
    assert.equal(calls[1].body.delete_unapproved, true);
  } finally {
    srv.close();
  }
});
