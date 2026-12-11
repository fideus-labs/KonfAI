// SPDX-License-Identifier: Apache-2.0
import { expect, test } from "@playwright/test";

// A recording as demo/record.mjs writes it: an index from each request to the file that answers it.
const answers: Record<string, unknown> = {
  "/konfai-logo.png?": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"/>',
  "/api/auth?": { required: false, authenticated: true },
  "/api/health?": { agent: "ready", tools: 50 },
  "/api/sessions?": { sessions: ["S"], titles: { S: "Lung study" }, datasets: {} },
  "/api/sessions/status?": { statuses: {} },
  "/api/system?": { gpus: [], ram: null, cpu: null },
  "/api/llm?": { current: "claude-code", model: "", options: [{ id: "claude-code", label: "Claude", models: [] }] },
  "/api/apps?session=apps": { apps: [] },
  "/api/device?": { devices: {}, default: "auto" },
  "/api/datasets?": { datasets: [] },
  "/api/chat/history?session=S": { messages: [] },
  "/api/experiment?session=S": { checkpoints: [], predictions: [], jobs: [] },
  "/api/experiment/ls?path=&session=S": { root: "/workspace", dirs: [], files: [{ name: "Config.yml" }] },
  "/api/live?session=S": "",
};
const keys = Object.keys(answers);

test("the demonstration answers from its recording, asks no Studio and refuses to run", async ({ page }) => {
  const asked: string[] = [];
  page.on("request", (r) => {
    const path = new URL(r.url()).pathname;
    if (/^\/(api|files)\/|konfai-logo/.test(path)) asked.push(path);
  });
  await page.route("**/demo-data/**", (route) => {
    const name = new URL(route.request().url()).pathname.split("/").pop()!;
    if (name === "index.json") return route.fulfill({ json: Object.fromEntries(keys.map((k, i) => [k, `${i}.json`])) });
    const answer = answers[keys[parseInt(name, 10)]];
    if (typeof answer !== "string") return route.fulfill({ json: answer });
    return route.fulfill({ body: answer, contentType: answer ? "image/svg+xml" : "text/event-stream" });
  });
  await page.goto("/demo.html");
  await expect(page.getByRole("button", { name: "Lung study" })).toBeVisible();
  await page.getByPlaceholder(/Describe a task/).fill("Train a model on my images");
  await page.keyboard.press("Enter");
  await expect(page.getByText(/This is a recorded demonstration/)).toBeVisible();
  expect(asked).toEqual([]);
});
