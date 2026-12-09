// SPDX-License-Identifier: Apache-2.0
//
// A phone shows one pane at a time: the pane bar reaches the conversation, the workspace and the runs,
// the composer stays in view, and nothing makes the page wider than the screen.
import { expect, test } from "@playwright/test";
import { studioRoutes } from "./studio-fixtures";

test("on a phone the shell is one column with a pane bar and no horizontal scroll", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await studioRoutes(page);
  await page.goto("/tests/harness.html");
  await page.evaluate(() => (window as any).__mount("App"));

  const bar = page.getByRole("navigation", { name: "Panels" });
  await expect(bar).toBeVisible();
  await expect(page.getByPlaceholder(/Describe a task/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Show experiments" })).toBeVisible();

  await bar.getByRole("button", { name: "Workspace" }).click();
  await expect(page.locator(".rpanel")).toBeVisible();
  await expect(page.getByPlaceholder(/Describe a task/)).toBeHidden();
  await bar.getByRole("button", { name: "Conversation" }).click();
  await expect(page.getByPlaceholder(/Describe a task/)).toBeVisible();

  const widths = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, inner: window.innerWidth }));
  expect(widths.scroll).toBeLessThanOrEqual(widths.inner);

  await page.getByRole("button", { name: "Show experiments" }).click();
  await expect(page.getByRole("button", { name: "Lung study" })).toBeVisible();
});

test("on a phone, hiding the terminal sheet keeps its shell", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await studioRoutes(page);
  let shellConnections = 0;
  await page.routeWebSocket("**/api/terminal", (socket) => {
    shellConnections += 1;
    socket.onMessage(() => undefined);
  });
  await page.goto("/tests/harness.html");
  await page.evaluate(() => (window as any).__mount("App"));

  const bar = page.getByRole("navigation", { name: "Panels" });
  await bar.getByRole("button", { name: "Open the terminal" }).click();
  await expect(page.locator(".term-sheet .cst")).toHaveText("connected");
  const opened = shellConnections;
  await bar.getByRole("button", { name: "Close the terminal" }).click();
  await expect(page.locator(".term-sheet")).toBeHidden();
  await bar.getByRole("button", { name: "Open the terminal" }).click();
  await expect(page.locator(".term-sheet .xterm")).toBeVisible();
  await expect(page.locator(".term-sheet .cst")).toHaveText("connected");
  expect(shellConnections).toBe(opened);

  // crossing the phone breakpoint keeps the same shell, both ways
  await page.setViewportSize({ width: 1280, height: 800 });
  await expect(page.locator(".console .cst")).toHaveText("connected");
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.locator(".term-sheet .cst")).toHaveText("connected");
  expect(shellConnections).toBe(opened);
});

test("a request made from a file's menu is a turn of the conversation", async ({ page }) => {
  await studioRoutes(page);
  await page.goto("/tests/harness.html");
  await page.evaluate(() => (window as any).__mount("App"));

  await page.getByText("ct.nii.gz").click({ button: "right" });
  await page.getByRole("menuitem", { name: "Inspect with Scout" }).click();
  await expect(page.locator(".chat-stack")).toContainText("Inspect this result with Scout: /workspace/ct.nii.gz");
});

test("a link with ?ask= writes the request in a new experiment and sends nothing", async ({ page }) => {
  await studioRoutes(page);
  const posted: string[] = [];
  page.on("request", (r) => r.method() === "POST" && posted.push(r.url()));
  await page.goto("/tests/harness.html?ask=Run%20HCedric%2FIMPACTSeg%3Acoarse-3d%20on%20my%20scan.");
  await page.evaluate(() => (window as any).__mount("App"));

  const composer = page.locator(".chat-stack textarea:visible");
  await expect(composer).toHaveValue("Run HCedric/IMPACTSeg:coarse-3d on my scan.");
  await expect(page).toHaveURL(/harness\.html$/); // a reload does not write it again
  await page.waitForTimeout(500);
  expect(posted.filter((url) => /sessions|chat/.test(url))).toEqual([]);
});

test("on a phone, a volume's path in the conversation opens the viewer", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await studioRoutes(page);
  await page.route("**/api/chat/history*", (route) =>
    route.fulfill({
      json: {
        messages: [
          { role: "user", text: "Where is the result?" },
          { role: "assistant", parts: [{ kind: "text", text: "It is `/workspace/ct.nii.gz`, beside `Config.yml`." }] },
        ],
      },
    }),
  );
  await page.goto("/tests/harness.html");
  await page.evaluate(() => (window as any).__mount("App"));

  const path = page.getByRole("button", { name: "/workspace/ct.nii.gz" });
  await expect(path).toBeVisible();
  await expect(page.locator(".chat-stack").getByRole("button", { name: "Config.yml" })).toHaveCount(0); // not a volume
  await path.click();
  await expect(page.locator(".rpanel")).toBeVisible();
  await expect(page.getByRole("button", { name: /3D Slicer/ })).toBeVisible();
});
