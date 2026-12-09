// SPDX-License-Identifier: Apache-2.0
import { expect, test } from "@playwright/test";
import { studioRoutes } from "./studio-fixtures";

const steps = { request: true, protocol: true, noise: true, rounds: true, report: true, test: false };
const summary = { name: "2026-12-01-lung", method: "reg@Preset", family: "lung", steps, stage: "report", rounds: 2, stopped: false };
const candidate = (label: string, alias: string, round: number, gain: number) => ({
  label,
  alias,
  round,
  set: [`weight=${round}`],
  gpu_seconds: 600,
  main: { gain, interval: [gain - 1, gain + 1], p_better: 0.9 },
  datasets: { LungCT: { measure: "tre", delta: gain / 2, p_better: 0.9, value: 1.5 } },
});
const page1 = {
  ...summary,
  baseline: "h0",
  history: ["h0", "h1", "h1"],
  tries: [candidate("h1", "smooth", 1, 4), candidate("h2", "coarse", 1, -0.5), candidate("h3", "smoother", 2, 4.5)],
  noise: { LungCT: { measure: "tre", threshold: 0.5 } },
  pairs: { LungCT: 10 },
  submission: null,
  documents: { report: "# What the rounds showed", request: "- **Question**: does a smoother field\n  register better?\n- **Lever**: tune" },
};

test("an experiment shows its candidates against the noise floor, its pick, and starts a run through the server", async ({ page }) => {
  let posted: unknown = null;
  let tries = page1.tries;
  await page.clock.install();
  await page.route("**/api/fidlab", (route) =>
    route.fulfill({ json: { configured: true, fabro: "http://127.0.0.1:32276", experiments: [summary, { ...summary, name: "study.0", stage: null }] } }),
  );
  await page.route("**/api/fidlab/experiment**", (route) => route.fulfill({ json: { ...page1, tries } }));
  await page.route("**/api/fidlab/runs", (route) => {
    posted = route.request().postDataJSON();
    return route.fulfill({ json: { experiment: "2026-12-06-new", run: "01RUN" } });
  });
  await page.goto("/tests/harness.html");
  await page.evaluate(() => (window as any).__mount("FidLab"));

  await expect(page.locator(".lab-item")).toHaveCount(2);
  await expect(page.locator(".lab-head h2")).toHaveText("lung");
  await expect(page.locator(".lab-try")).toHaveCount(3);
  await expect(page.locator(".lab-try.pick")).toHaveCount(1); // the incumbent after the last round
  // The test was never read: the host's command is shown, and nothing in the window reads it.
  await expect(page.locator(".lab-test code")).toHaveText("python lab/fidlab.py approve 2026-12-01-lung");

  await expect(page.locator(".lab-ask")).toHaveText("does a smoother field register better?");

  // The replay starts before the first round, brings the rounds back one by one, and ends on the whole page.
  await page.getByRole("button", { name: "Replay the rounds" }).click();
  await expect(page.locator(".lab-try.later")).toHaveCount(3);
  await expect(page.locator(".lab-try.pick")).toHaveCount(0);
  await page.clock.runFor(800);
  await expect(page.locator(".lab-try.later")).toHaveCount(1);
  await expect(page.locator(".step.live")).toContainText("Round 1 of 2");
  await page.clock.runFor(3100);
  await expect(page.locator(".later")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Replay the rounds" })).toBeVisible();

  await page.locator(".lab-try").nth(1).click();
  await expect(page.locator(".lab-detail")).toContainText("worse by 0.250");
  await page.getByRole("tab", { name: "Report" }).click();
  await expect(page.locator(".lab-doc h1")).toHaveText("What the rounds showed");

  // A run goes on while the window is open: its next candidate appears without reopening it.
  tries = [...page1.tries, candidate("h4", "finer", 3, 5)];
  await page.getByRole("tab", { name: "Rounds" }).click();
  await page.clock.fastForward(10000);
  await expect(page.locator(".lab-try")).toHaveCount(4);

  await page.getByRole("button", { name: "New run" }).click();
  await expect(page.getByRole("button", { name: "Start run" })).toBeDisabled();
  await page.getByLabel("Experiment name").fill("2026-12-06-new");
  await page.getByLabel("What should it find out?").fill("Tune the lung preset");
  await page.getByRole("button", { name: "Start run" }).click();
  await expect(page.locator(".lab-note")).toContainText("Run 01RUN started");
  expect(posted).toEqual({ experiment: "2026-12-06-new", goal: "Tune the lung preset" });
});

test("with no checkout the page says how to connect one, and starts nothing", async ({ page }) => {
  await page.route("**/api/fidlab", (route) => route.fulfill({ json: { configured: false, experiments: [] } }));
  await page.goto("/tests/harness.html");
  await page.evaluate(() => (window as any).__mount("FidLab"));
  await expect(page.locator(".zoo-empty code")).toHaveText("KONFAI_STUDIO_FIDLAB");
  await expect(page.getByRole("button", { name: "New run" })).toHaveCount(0);
});

test("FidLab and Scout open on a page of their own, and Studio links to them", async ({ page }) => {
  await studioRoutes(page);
  await page.route("**/api/fidlab", (route) => route.fulfill({ json: { configured: false, experiments: [] } }));
  await page.route("**/api/scout/reports?**", (route) => route.fulfill({ json: { reports: [] } }));
  const open = async (address: string) => {
    await page.goto("about:blank"); // a hash alone would not load the page again
    await page.goto(`/tests/harness.html${address}`);
    await page.evaluate(() => (window as any).__mount("App"));
  };
  await open("?app=fidlab");
  await expect(page.locator(".zoo.lab")).toBeVisible();
  await expect(page.locator(".titlebar")).toHaveCount(0); // no Studio around it
  await expect(page).toHaveTitle("FidLab");

  await open("?app=scout&session=S");
  await expect(page.getByLabel("Experiment")).toHaveValue("S");
  await expect(page.locator(".scout")).toContainText("No inspection yet.");
  await expect(page.locator(".titlebar")).toHaveCount(0);

  // Studio keeps the reports of its experiment in a tab, and links to both pages.
  await open("#scout");
  await expect(page.getByRole("button", { name: "Scout", pressed: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "FidLab" })).toHaveAttribute("href", "?app=fidlab");
  await expect(page.getByRole("link", { name: "On its own page" })).toHaveAttribute("href", "?app=scout&session=S");
  await page.getByRole("button", { name: "Workspace" }).click(); // the link held the tab only until the user picked one
  await expect(page.getByRole("button", { name: "Workspace", pressed: true })).toBeVisible();

  // Same tab, and Studio stays alive behind: what was typed is still there on the way back, by the link or by Back.
  const draft = page.locator("textarea").first();
  await draft.fill("half a question");
  await page.getByRole("link", { name: "FidLab" }).click();
  await expect(page.locator(".zoo.lab")).toBeVisible();
  await expect(draft).toBeHidden();
  await expect(page).toHaveTitle("FidLab");
  await page.getByRole("link", { name: "Studio" }).click();
  await expect(page.locator(".zoo.lab")).toHaveCount(0);
  await expect(draft).toHaveValue("half a question");
  await page.goBack();
  await expect(page.locator(".zoo.lab")).toBeVisible();
  expect(page.context().pages()).toHaveLength(1);
});
