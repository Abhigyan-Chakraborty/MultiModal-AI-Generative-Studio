import path from "node:path";
import dotenv from "dotenv";
import { createApp } from "./app";

dotenv.config({ path: path.resolve(__dirname, "../../.env") });

const frontendDistDir = path.resolve(__dirname, "../../frontend/dist");

const port = Number(process.env.PORT || 3001);
const app = createApp({
  ollamaUrl: process.env.OLLAMA_URL || "http://127.0.0.1:11434",
  ollamaModel: process.env.OLLAMA_MODEL || "llama3.2",
  aiWorkerUrl: process.env.AI_WORKER_URL || "http://127.0.0.1:8000",
  aiWorkerTimeoutMs: Number(process.env.AI_WORKER_TIMEOUT_MS || 1200000),
  maxPayloadMb: Number(process.env.MAX_PAYLOAD_MB || 500),
  frontendDistDir,
});

const server = app.listen(port, "127.0.0.1", () => {
  console.log(`Nay's Imaginations server listening on http://127.0.0.1:${port}`);
});
server.requestTimeout = Number(process.env.AI_WORKER_TIMEOUT_MS || 1200000) + 60000;
server.headersTimeout = 60000;
