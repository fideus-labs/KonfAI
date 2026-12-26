// SPDX-License-Identifier: Apache-2.0
import { expect, test } from "@playwright/test";
import { studioRoutes, mount } from "./studio-fixtures";

test("a run stopped on purpose reads as stopped, and one that broke as failed", async ({ page }) => {
  let kind = "cancelled";
  await studioRoutes(page);
  await page.route("**/api/experiment?**", (route) =>
    route.fulfill({
      json: { checkpoints: [], predictions: [], jobs: [{ run: "R", kind: "train", status: "killed" }], workflow: { stage: "failed", dataset: "/data", diagnosis: { kind } } },
    }),
  );
  const open = async () => {
    await mount(page, "App");
  };

  await open();
  await expect(page.locator(".chat-stage")).toHaveText("Stopped");
  await expect(page.locator(".chat-stage")).not.toHaveClass(/failed/);

  kind = "out_of_memory";
  await open();
  await expect(page.locator(".chat-stage")).toHaveText("Failed");
  await expect(page.locator(".chat-stage")).toHaveClass(/failed/);
});

test("after a refused effort, the page shows the backend the server kept", async ({ page }) => {
  await studioRoutes(page);
  const efforts = [{ id: "", label: "Default" }];
  const options = [
    { id: "claude-code", label: "Claude Code", available: true, models: [], efforts: [...efforts, { id: "max", label: "Max" }] },
    { id: "anthropic", label: "Anthropic API", available: true, models: [], efforts },
  ];
  let current = "claude-code";
  await page.route("**/api/llm", async (route) => {
    const asked = route.request().method() === "POST" ? route.request().postDataJSON() : {};
    if (asked.effort) return route.fulfill({ status: 400, json: { detail: "this backend does not offer that effort" } });
    if (asked.brain) {
      current = asked.brain; // saved first, answered after the effort was refused
      await new Promise((done) => setTimeout(done, 300));
    }
    return route.fulfill({ json: { current, model: "", effort: "", options } });
  });
  await mount(page, "App");
  await page.getByRole("button", { name: "Assistant settings: model, effort and device" }).click();

  await page.getByLabel("Assistant", { exact: true }).selectOption("anthropic");
  await page.getByLabel("Effort", { exact: true }).selectOption("max");

  await expect(page.getByLabel("Assistant", { exact: true })).toHaveValue("anthropic");
});

test("a deletion the server refuses says why and keeps the experiment", async ({ page }) => {
  await studioRoutes(page);
  await page.route("**/api/sessions/delete", (route) =>
    route.fulfill({ status: 409, json: { detail: "job job-1 could not be stopped" } }));
  await mount(page, "App");
  let question = "";
  page.once("dialog", (dialog) => {
    question = dialog.message();
    return dialog.accept();
  });
  await page.getByRole("button", { name: "Experiment actions" }).click();
  await page.getByRole("menuitem", { name: "Delete experiment" }).click();

  await expect(page.locator(".toast")).toHaveText("Not deleted: job job-1 could not be stopped");
  await expect(page.getByRole("button", { name: "Lung study" })).toBeVisible();
  expect(question).toContain("A job still running is stopped");
});

test("a first message whose experiment could not be created stays in the composer", async ({ page }) => {
  await studioRoutes(page);
  await page.route("**/api/sessions", (route) =>
    route.fulfill(route.request().method() === "POST" ? { status: 503, json: { detail: "disk full" } } : { json: { sessions: [] } }));
  await mount(page, "App");
  const composer = page.getByLabel("Message to the assistant");
  await composer.fill("Segment the lungs");
  await composer.press("Enter");

  await expect(page.locator(".toast")).toHaveText("Experiment not created: disk full");
  await expect(composer).toHaveValue("Segment the lungs");
});

test("the title that ends an answer's stream leaves the next answer running", async ({ page }) => {
  await studioRoutes(page);
  // A stream of the test's own: a routed answer is given whole.
  await page.addInitScript(() => {
    const real = window.fetch;
    const streams: ReadableStreamDefaultController[] = ((window as any).__answers = []);
    window.fetch = (input, init) =>
      String(input) === "/api/chat"
        ? Promise.resolve(new Response(new ReadableStream({ start: (stream) => void streams.push(stream) })))
        : real(input, init);
  });
  const tell = (answer: number, event: object | null) =>
    page.evaluate(([answer, event]) => {
      const stream = (window as any).__answers[answer];
      if (event) stream.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
      else stream.close();
    }, [answer, event] as const);
  await mount(page, "App");
  await page.getByRole("button", { name: "Lung study" }).click();
  const composer = page.getByRole("textbox", { name: "Message to the assistant" }); // by role: the one on screen
  const send = async (text: string) => {
    await composer.fill(text);
    await composer.press("Enter");
  };

  await send("one");
  await tell(0, { type: "done" });
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
  await send("two");
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  await tell(0, { type: "title", title: "Lungs" });
  await tell(0, null);
  await expect(page.getByRole("button", { name: "Lungs" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
});

test("the terminal opened again after its shell ended is the only one", async ({ page }) => {
  await studioRoutes(page);
  let shells = 0;
  await page.routeWebSocket("**/api/terminal", (shell) => {
    shells += 1;
    shell.onMessage(() => shells === 1 && shell.close());
  });
  await mount(page, "App");
  await page.getByRole("button", { name: "Open terminal" }).click();
  await expect(page.locator(".xterm")).toContainText("shell ended");
  await page.getByRole("button", { name: "Collapse terminal" }).click();
  await page.getByRole("button", { name: "Open terminal" }).click();

  await expect(page.locator(".console .cst")).toHaveText("connected");
  await expect(page.locator(".xterm")).toHaveCount(1);
  expect(shells).toBe(2);
});
