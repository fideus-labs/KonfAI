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
