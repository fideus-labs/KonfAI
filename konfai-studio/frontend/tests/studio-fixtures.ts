// SPDX-License-Identifier: Apache-2.0
import type { Page } from "@playwright/test";
import type { JobStream, RunFeed } from "../src/useJobStream";

export function finishedRun(run: string, kind: string): RunFeed {
  return { key: `${run} ${kind}`, run, kind, base: `${kind === "evaluation" ? "Evaluations" : "Statistics"}/${run}`,
    data: "", outputs: [], status: "done", startedAt: 0, series: {}, controls: [], live: null };
}

export function idleStream(runs: RunFeed[] = []): JobStream {
  return { lines: [], runs, activeRun: "", run: "", job: "", status: "", kind: "", metricNonce: 0, doneNonce: 0 };
}

// The test page with one component rendered: `query` is the address's, as a link from outside would give it.
export async function mount(page: Page, name: string, props: object = {}, query = "") {
  await page.goto(`/tests/harness.html${query}`);
  await page.evaluate(([name, props]) => (window as any).__mount(name, props), [name, props] as const);
}

// Real components; only the local HTTP boundary is replaced. No model, shell or agent is launched.
export async function studioRoutes(page: Page) {
  await page.route("**/konfai-logo.png", (route) => route.fulfill({ contentType: "image/svg+xml",
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"/>' }));
  await page.route("**/api/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/live") return route.fulfill({ status: 200, contentType: "text/event-stream", body: "" });
    const bodies: Record<string, unknown> = {
      "/api/auth": { required: false, authenticated: true },
      "/api/health": { agent: "ready", tools: 50 },
      "/api/sessions": { sessions: ["S"], titles: { S: "Lung study" }, datasets: {} },
      "/api/sessions/status": { statuses: {} },
      "/api/system": { gpus: [], ram: null, cpu: null },
      "/api/llm": { current: "claude-code", model: "", options: [{ id: "claude-code", label: "Claude Code", detail: "", available: true, models: [] }] },
      "/api/apps": { apps: [] },
      "/api/device": { devices: {}, default: "auto" },
      "/api/datasets": { datasets: [] },
      "/api/chat/history": { messages: [] },
      "/api/experiment": { checkpoints: [], predictions: [], jobs: [] },
      "/api/experiment/ls": { root: "/workspace", dirs: [], files: [{ name: "Config.yml" }, { name: "ct.nii.gz" }] },
      "/api/experiment/file": { name: "Config.yml", content: "Trainer: {}", editable: true },
    };
    return route.fulfill({ json: bodies[path] ?? {} });
  });
}
