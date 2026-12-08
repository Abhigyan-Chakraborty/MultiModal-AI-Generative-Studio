/**
 * Runs Express server unit tests and writes dedicated per-test logs (both PASSED and FAILED):
 *   - Latest run : `logs/server_unit/<suite>/<test_name>.log`
 *   - Iteration  : `logs/server_unit/iterations/run_<timestamp>/<suite>/<test_name>.log`
 *   - Summaries  : `summary.log`, `passed_tests.log`, `failed_tests.log`
 */

import fs from "node:fs";
import path from "node:path";
import { run } from "node:test";
import { spec } from "node:test/reporters";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const serverDir = path.resolve(__dirname, "..");
const projectRoot = path.resolve(serverDir, "..");
const logsRoot = path.join(projectRoot, "logs", "server_unit");
const runId = `run_${new Date().toISOString().replace(/[-:]/g, "").replace(/\..+/, "").replace("T", "_")}`;
const iterRoot = path.join(logsRoot, "iterations", runId);
const testsDir = path.join(serverDir, "tests");

function sanitize(name: string): string {
  return name.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 140) || "test";
}

const files = fs
  .readdirSync(testsDir)
  .filter((f) => f.endsWith(".test.ts"))
  .sort()
  .map((f) => path.join(testsDir, f));

fs.mkdirSync(logsRoot, { recursive: true });
fs.mkdirSync(iterRoot, { recursive: true });

interface SummaryRecord {
  suite: string;
  name: string;
  status: "PASSED" | "FAILED";
  durationMs: number;
  latestRelPath: string;
  iterRelPath: string;
  errorSummary: string;
}

const summary: SummaryRecord[] = [];
const stream = run({ files });
stream.compose(spec).pipe(process.stdout);

const writeTestLog = (status: "PASSED" | "FAILED", event: any) => {
  const suiteName = event.file ? path.basename(event.file, ".test.ts") : "general";
  const latestSuiteDir = path.join(logsRoot, suiteName);
  const iterSuiteDir = path.join(iterRoot, suiteName);
  fs.mkdirSync(latestSuiteDir, { recursive: true });
  fs.mkdirSync(iterSuiteDir, { recursive: true });

  const logFileName = `${sanitize(event.name)}.log`;
  const latestPath = path.join(latestSuiteDir, logFileName);
  const iterPath = path.join(iterSuiteDir, logFileName);
  const durationMs = Number(event.details?.duration_ms ?? 0);

  const lines = [
    "=== Server Unit Test Log ===",
    `RunID    : ${runId}`,
    `Suite    : ${suiteName}`,
    `Test     : ${event.name}`,
    `Status   : ${status}`,
    `Duration : ${durationMs.toFixed(2)} ms`,
    `Logged   : ${new Date().toISOString()}`,
    "=".repeat(60),
  ];

  let errorSummary = "";
  if (status === "FAILED" && event.details?.error) {
    const errText = String(event.details.error?.stack || event.details.error);
    errorSummary = errText.split(/\r?\n/)[0] || "Failed";
    lines.push("Error:", errText);
  }

  const content = lines.join("\n") + "\n";
  fs.writeFileSync(latestPath, content, "utf-8");
  fs.writeFileSync(iterPath, content, "utf-8");

  summary.push({
    suite: suiteName,
    name: event.name,
    status,
    durationMs,
    latestRelPath: path.relative(projectRoot, latestPath),
    iterRelPath: path.relative(projectRoot, iterPath),
    errorSummary,
  });
};

stream.on("test:pass", (event) => {
  if (event.nesting === 0) writeTestLog("PASSED", event);
});

stream.on("test:fail", (event) => {
  if (event.nesting === 0) writeTestLog("FAILED", event);
});

function writeSummaries(targetDir: string, useIter: boolean) {
  const passed = summary.filter((s) => s.status === "PASSED");
  const failed = summary.filter((s) => s.status === "FAILED");
  const fmt = (recs: SummaryRecord[]) =>
    recs.map((s) => {
      const p = useIter ? s.iterRelPath : s.latestRelPath;
      const err = s.errorSummary ? ` | ${s.errorSummary}` : "";
      return `[${s.status.padEnd(7)}] ${s.durationMs.toFixed(2).padStart(8)}ms  ${s.suite}::${s.name} -> ${p}${err}`;
    });

  const header = [
    `=== Server Unit Test Summary (${runId} | ${new Date().toISOString()}) ===`,
    `Total: ${summary.length} | Passed: ${passed.length} | Failed: ${failed.length}`,
    "=".repeat(80),
  ];

  fs.writeFileSync(path.join(targetDir, "summary.log"), [...header, ...fmt(summary)].join("\n") + "\n", "utf-8");
  fs.writeFileSync(
    path.join(targetDir, "passed_tests.log"),
    [`=== Passed Tests (${passed.length}) ===`, ...fmt(passed)].join("\n") + "\n",
    "utf-8"
  );
  fs.writeFileSync(
    path.join(targetDir, "failed_tests.log"),
    [`=== Failed Tests (${failed.length}) ===`, ...fmt(failed)].join("\n") + "\n",
    "utf-8"
  );
}

stream.on("end", () => {
  writeSummaries(logsRoot, false);
  writeSummaries(iterRoot, true);
  if (summary.some((s) => s.status === "FAILED")) process.exitCode = 1;
});
