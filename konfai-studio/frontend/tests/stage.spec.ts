// SPDX-License-Identifier: Apache-2.0
import { expect, test } from "@playwright/test";
import { studioRoutes } from "./studio-fixtures";

test("a run stopped on purpose reads as stopped, and one that broke as failed", async ({ page }) => {
  let kind = "cancelled";
  await studioRoutes(page);
  await page.route("**/api/experiment?**", (route) =>
    route.fulfill({
      json: { checkpoints: [], predictions: [], jobs: [{ run: "R", kind: "train", status: "killed" }], workflow: { stage: "failed", dataset: "/data", diagnosis: { kind } } },
    }),
  );
  const open = async () => {
    await page.goto("/tests/harness.html");
    await page.evaluate(() => (window as any).__mount("App"));
  };

  await open();
  await expect(page.locator(".chat-stage")).toHaveText("Stopped");
  await expect(page.locator(".chat-stage")).not.toHaveClass(/failed/);

  kind = "out_of_memory";
  await open();
  await expect(page.locator(".chat-stage")).toHaveText("Failed");
  await expect(page.locator(".chat-stage")).toHaveClass(/failed/);
});
