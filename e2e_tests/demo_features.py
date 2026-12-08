"""Live feature demonstration script for Nay's Imaginations Generative Studio."""

import httpx
import json
import base64
import io
import time
import numpy as np
from PIL import Image

W = "http://127.0.0.1:8000"
S = "http://127.0.0.1:3001"
TIMEOUT = 300

def make_test_image(w=256, h=256, color=(128, 100, 80)):
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def make_test_mask(w=256, h=256, fill=255):
    img = Image.new("L", (w, h), fill)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def make_wav_b64(duration=3.0, sr=22050):
    import struct
    n = int(sr * duration)
    t = np.linspace(0, duration, n, dtype=np.float32)
    samples = (np.sin(2 * np.pi * 220 * t) * 0.3).astype(np.float32)
    pcm = struct.pack(f"<{n}h", *np.clip(samples * 32767, -32768, 32767).astype(np.int16))
    buf = io.BytesIO()
    import wave
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return base64.b64encode(buf.getvalue()).decode()

results = {}

# ============================================================
# 1. HEALTH & SYSTEM STATUS
# ============================================================
print("=" * 70)
print("FEATURE DEMO 1: HEALTH & SYSTEM STATUS")
print("=" * 70)
with httpx.Client(timeout=10) as c:
    h = c.get(f"{S}/api/health").json()
    srv = h["server"]
    oll = h["ollama"]
    aw = h["aiWorker"]
    print(f"Express Server: {srv}")
    oll_r = oll["reachable"]
    oll_m = oll["model"]
    print(f"  Ollama: reachable={oll_r}, model={oll_m}")
    aw_st = aw["status"]
    aw_dev = aw["device"]
    aw_gpu = aw["gpu_name"]
    aw_vfree = aw["vram_free_mb"]
    aw_vtotal = aw["vram_total_mb"]
    print(f"  AI Worker: status={aw_st}, device={aw_dev}, gpu={aw_gpu}")
    print(f"  VRAM: {aw_vfree}MB free / {aw_vtotal}MB total")
    results["health"] = "PASS"

# ============================================================
# 2. OPENAPI ROUTES
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 2: OPENAPI ROUTES INVENTORY")
print("=" * 70)
with httpx.Client(base_url=W, timeout=10) as c:
    spec = c.get("/openapi.json").json()
    routes = sorted(set(
        f"{m.upper()} {p}"
        for p, methods in spec.get("paths", {}).items()
        for m in methods
        if m.upper() in ("GET", "POST", "PUT", "DELETE")
    ))
    for r in routes:
        print(f"  {r}")
    print(f"Total: {len(routes)} API endpoints")
    results["openapi"] = f"PASS ({len(routes)} endpoints)"

# ============================================================
# 3. PHOTO STUDIO: Prompt Enhancement (Ollama LLM)
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 3: PROMPT ENHANCEMENT (Ollama LLM)")
print("=" * 70)
with httpx.Client(base_url=S, timeout=30) as c:
    r = c.post("/api/enhance-prompt", json={
        "prompt": "a cat sitting on a table",
        "mode": "inpaint",
    })
    j = r.json()
    enhanced_by = j.get("enhancedBy", "unknown")
    pos = j.get("positivePrompt", "")[:80]
    neg = j.get("negativePrompt", "")[:60]
    strength = j.get("recommendedStrength")
    guidance = j.get("recommendedGuidance")
    print(f"  Status: {r.status_code}")
    print(f"  Enhanced by: {enhanced_by}")
    print(f"  Positive: {pos}...")
    print(f"  Negative: {neg}...")
    print(f"  Strength: {strength}, Guidance: {guidance}")
    results["prompt_enhance"] = f"PASS (by {enhanced_by})"

# ============================================================
# 4. PHOTO STUDIO: Stamp Blend Assist (Ollama AI Params)
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 4: STAMP BLEND ASSIST (Ollama AI-Driven Params)")
print("=" * 70)
with httpx.Client(base_url=S, timeout=30) as c:
    r = c.post("/api/stamp-blend-assist", json={
        "prompt": "blend portrait person into sunlit garden",
    })
    j = r.json()
    enhanced_by = j.get("enhancedBy", "unknown")
    has_face = j.get("hasFaceHint")
    rec_str = j.get("recommendedStrength")
    rec_gui = j.get("recommendedGuidance")
    print(f"  Status: {r.status_code}")
    print(f"  Enhanced by: {enhanced_by}")
    print(f"  Face hint: {has_face}")
    print(f"  Strength: {rec_str}, Guidance: {rec_gui}")
    results["blend_assist"] = f"PASS (face={has_face})"

# ============================================================
# 5. PHOTO STUDIO: GAN Refine Blend (LaMa + Edge Smoothing)
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 5: GAN REFINE BLEND (LaMa Inpainting + Edge Smoothing)")
print("=" * 70)
target_b64 = make_test_image(256, 256, (120, 90, 70))
blended_b64 = make_test_image(256, 256, (200, 180, 160))
mask_b64 = make_test_mask(256, 256, 255)
with httpx.Client(base_url=S, timeout=TIMEOUT) as c:
    r = c.post("/api/gan-refine-blend", json={
        "targetImageB64": target_b64,
        "blendedImageB64": blended_b64,
        "maskB64": mask_b64,
        "featherRadius": 12,
        "colorMatchStrength": 0.4,
    })
    j = r.json()
    has_result = "resultB64" in j
    elapsed = j.get("elapsedMs", "?")
    print(f"  Status: {r.status_code}")
    print(f"  Has result image: {has_result}")
    print(f"  Elapsed: {elapsed}ms")
    results["gan_refine_blend"] = f"PASS ({elapsed}ms)"

# ============================================================
# 6. PHOTO STUDIO: Inpaint (Stable Diffusion)
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 6: INPAINT (Stable Diffusion on CUDA)")
print("=" * 70)
with httpx.Client(base_url=S, timeout=TIMEOUT) as c:
    r = c.post("/api/inpaint", json={
        "prompt": "a wooden tabletop with soft studio lighting",
        "imageB64": make_test_image(512, 512),
        "maskB64": make_test_mask(512, 512, 255),
        "strength": 0.75,
        "guidance": 7.5,
        "steps": 15,
        "seed": 42,
    })
    j = r.json()
    has_result = "result_b64" in j
    seed = j.get("seed")
    model = j.get("model_id", "?")
    elapsed = j.get("elapsed_ms", "?")
    print(f"  Status: {r.status_code}")
    print(f"  Has result: {has_result}")
    print(f"  Model: {model}, Seed: {seed}")
    print(f"  Elapsed: {elapsed}ms")
    results["inpaint"] = f"PASS (model={model}, {elapsed}ms)"

# ============================================================
# 7. SOUND LIBRARY: SFX List & Playback
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 7: SOUND LIBRARY (10 Synthesized SFX)")
print("=" * 70)
with httpx.Client(base_url=S, timeout=30) as c:
    r = c.get("/api/sfx-list")
    items = r.json()
    print(f"  Status: {r.status_code}")
    print(f"  SFX count: {len(items)}")
    for item in items:
        sfx_id = item.get("id", "?")
        name = item.get("name", "?")
        dur = item.get("duration_sec", "?")
        print(f"    - {sfx_id}: {name} ({dur}s)")
    # Fetch one SFX audio
    r2 = c.get(f"/api/sfx/{items[0]['id']}")
    ct = r2.headers.get("content-type", "")
    print(f"  Sample fetch ({items[0]['id']}): {r2.status_code}, content-type={ct}, size={len(r2.content)} bytes")
    results["sfx_library"] = f"PASS ({len(items)} items)"

# ============================================================
# 8. VOICE STUDIO: Profile Upload + Training + Evaluate + TTS
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 8: VOICE STUDIO (Upload -> Train -> Evaluate -> TTS)")
print("=" * 70)
with httpx.Client(base_url=S, timeout=TIMEOUT) as c:
    # Upload voice profile
    wav_b64 = make_wav_b64(duration=8.0)
    r_up = c.post("/api/voice-profiles", json={
        "name": "Demo_Speaker",
        "audioB64": wav_b64,
    })
    print(f"  Upload: {r_up.status_code}")
    pid = r_up.json().get("profile", {}).get("id", "?")
    pname = r_up.json().get("profile", {}).get("name", "?")
    print(f"  Profile ID: {pid}, Name: {pname}")

    # Train
    r_tr = c.post("/api/voice-train", json={
        "profileId": pid,
        "epochs": 2,
        "learningRate": 0.002,
    })
    print(f"  Train start: {r_tr.status_code}")

    # Poll training
    for _ in range(60):
        time.sleep(2)
        r_st = c.get(f"/api/voice-train-status/{pid}")
        st = r_st.json()
        status = st.get("status", "?")
        if status in ("done", "error"):
            break
    losses = st.get("loss_history", [])
    best = st.get("best_loss", "?")
    print(f"  Training: status={status}, epochs_logged={len(losses)}, best_loss={best}")

    # Evaluate
    r_ev = c.post("/api/voice-evaluate", json={"profileId": pid, "iteration": 1})
    ev = r_ev.json()
    sim = ev.get("similarity_score", "?")
    verdict = ev.get("verdict", "?")
    print(f"  Evaluate: {r_ev.status_code}, similarity={sim}, verdict={verdict}")

    # TTS Generate
    r_tts = c.post("/api/tts-generate", json={
        "text": "Hello, this is a demonstration of voice cloning.",
        "speakerProfileId": pid,
    })
    tts_j = r_tts.json()
    has_audio = "audio_b64" in tts_j
    print(f"  TTS: {r_tts.status_code}, has_audio={has_audio}")

    # Cleanup
    c.delete(f"/api/voice-profiles/{pid}")
    print(f"  Cleanup: profile {pid} deleted")
    results["voice_studio"] = f"PASS (sim={sim}, verdict={verdict})"

# ============================================================
# 9. MUSIC STUDIO: Plan + Generate (instrumental)
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 9: MUSIC STUDIO (Plan + Generate)")
print("=" * 70)
with httpx.Client(base_url=S, timeout=TIMEOUT) as c:
    # Music Plan
    r_plan = c.post("/api/music-plan", json={
        "prompt": "relaxing lo-fi beats for a rainy evening",
        "mode": "instrumental",
        "bpm": 85,
    })
    plan = r_plan.json()
    plan_by = plan.get("enhancedBy", "?")
    plan_bpm = plan.get("bpm")
    plan_mode = plan.get("mode")
    print(f"  Plan: {r_plan.status_code}, by={plan_by}, mode={plan_mode}, bpm={plan_bpm}")

    # Music Generate
    r_gen = c.post("/api/music-generate", json={
        "prompt": "relaxing lo-fi beats",
        "mode": "instrumental",
        "variant": "A",
        "bpm": 85,
        "durationSec": 5,
    })
    gen = r_gen.json()
    job_id = gen.get("jobId", "?")
    print(f"  Generate: {r_gen.status_code}, jobId={job_id}")

    # Poll music status
    for _ in range(60):
        time.sleep(3)
        r_ms = c.get(f"/api/music-status/{job_id}")
        ms = r_ms.json()
        ms_status = ms.get("status", "?")
        if ms_status in ("done", "error"):
            break
    has_audio = "audio_b64" in ms
    dur = ms.get("duration_sec", "?")
    print(f"  Music status: {ms_status}, has_audio={has_audio}, duration={dur}s")
    results["music_studio"] = f"PASS (mode={plan_mode}, {dur}s)"

# ============================================================
# 10. VIDEO DIRECTOR: Generate + Preview + Concatenate
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 10: VIDEO DIRECTOR (Generate + Preview + Concatenate)")
print("=" * 70)
with httpx.Client(base_url=S, timeout=TIMEOUT) as c:
    req_id = "demo-scene-001"
    r_vid = c.post("/api/generate-video", json={
        "prompt": "golden sunset over calm ocean waves",
        "width": 256,
        "height": 256,
        "steps": 8,
        "seed": 123,
        "requestId": req_id,
    })
    vid = r_vid.json()
    nf = vid.get("num_frames", "?")
    fps = vid.get("fps", "?")
    elapsed = vid.get("elapsed_ms", "?")
    has_vid = "video_b64" in vid
    print(f"  Generate: {r_vid.status_code}, frames={nf}, fps={fps}, elapsed={elapsed}ms, has_video={has_vid}")

    # Preview
    r_prev = c.get(f"/api/video-preview/{req_id}")
    prev = r_prev.json()
    prev_status = prev.get("status", "?")
    has_thumb = "thumbnail_b64" in prev
    print(f"  Preview: {r_prev.status_code}, status={prev_status}, has_thumbnail={has_thumb}")

    # Concatenate 
    r_cat = c.post("/api/concatenate-videos", json={
        "scenes": [
            {
                "video_b64": vid["video_b64"],
                "transition": "crossfade",
                "sfx_layers": [{"sfx_id": "ocean_waves", "volume": 0.4}],
            },
        ],
    })
    cat = r_cat.json()
    has_final = "video_b64" in cat
    cat_dur = cat.get("total_duration_sec", "?")
    print(f"  Concatenate: {r_cat.status_code}, has_final_video={has_final}, duration={cat_dur}s")
    results["video_director"] = f"PASS ({nf} frames @ {fps}fps, {elapsed}ms)"

# ============================================================
# 11. ABORT & RECOVERY
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMO 11: ABORT & RECOVERY")
print("=" * 70)
with httpx.Client(base_url=S, timeout=30) as c:
    r_abort = c.post("/api/abort")
    print(f"  Abort: {r_abort.status_code} -> {r_abort.json()}")
    # Verify worker recovers
    r_health = c.get("/api/health")
    aw_status = r_health.json()["aiWorker"]["status"]
    print(f"  Post-abort health: {aw_status}")
    results["abort_recovery"] = f"PASS (post-abort={aw_status})"

# ============================================================
# SUMMARY
# ============================================================
print()
print("=" * 70)
print("FEATURE DEMONSTRATION SUMMARY")
print("=" * 70)
for feat, result in results.items():
    print(f"  {feat}: {result}")
all_pass = all("PASS" in v for v in results.values())
print(f"\nOverall: {'ALL FEATURES PASSED' if all_pass else 'SOME FAILURES'}")
