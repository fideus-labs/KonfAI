// SPDX-License-Identifier: Apache-2.0
import { expect, test } from "@playwright/test";
import { tinyNifti } from "./nifti";
import { finishedRun, idleStream, studioRoutes, mount } from "./studio-fixtures";

const cases = [
  { endpoint: "previews", label: "model samples", run: "trial-a", kind: "train",
    data: { previews: [{ label: "Training/CT", steps: [1] }] }, result: ".sample-card" },
  { endpoint: "evaluations", label: "evaluation scores", run: "trial-a", kind: "evaluation",
    data: { runs: [{ run: "trial-a", split: "TRAIN", metrics: [{ name: "Dice", mean: 0.95 }],
      case_rows: [] }] }, result: ".evrun" },
  { endpoint: "leaderboard", label: "the leaderboard", run: "", kind: "train",
    data: { leaderboards: { Dice: [{ run_name: "trial-a", value: 0.95, direction: "max" }] } }, result: ".lb-card" },
];

for (const scenario of cases) {
  test(`${scenario.endpoint} shows a failed request and Retry recovers the actual panel`, async ({ page }) => {
    await studioRoutes(page);
    let requests = 0;
    await page.route(`**/api/${scenario.endpoint}?**`, (route) => {
      requests += 1;
      return requests === 1 ? route.fulfill({ status: 503, body: "unavailable" }) : route.fulfill({ json: scenario.data });
    });
    const stream = idleStream([finishedRun("trial-a", scenario.kind), finishedRun("trial-b", "train")]);
    await mount(page, "PanelProbe", { stream });
    await page.getByRole("button", { name: scenario.run ? /trial-a/ : "Leaderboard", exact: !scenario.run }).click();

    const failure = page.getByRole("alert");
    await expect(failure).toContainText(`Could not load ${scenario.label}: 503`);
    await expect(page.getByText(/no evaluations? yet|No TRAIN evaluations yet/i)).toHaveCount(0);
    await failure.getByRole("button", { name: "Retry" }).click();
    await expect(failure).toHaveCount(0);
    await expect(page.locator(scenario.result)).toBeVisible();
    expect(requests).toBe(2);
  });
}

test("after a tab picked by hand, the panel still follows what the assistant shows and launches", async ({ page }) => {
  await studioRoutes(page);
  await page.route("**/files/volume**", (route) =>
    route.fulfill({ status: 200, contentType: "application/gzip", body: tinyNifti() }),
  );
  await page.goto("/tests/harness.html");
  const runs = [finishedRun("trial-a", "train"), finishedRun("trial-b", "train")];
  const mount = (props: object) => page.evaluate((props) => (window as any).__mount("PanelProbe", props), props);
  const pressed = (name: string | RegExp) => page.getByRole("button", { name, exact: true, pressed: true });
  await mount({ stream: idleStream(runs) });

  await page.getByRole("button", { name: "Leaderboard", exact: true }).click();
  const pointed = { path: "/workspace/ct.nii.gz", nonce: 1 };
  await mount({ stream: idleStream(runs), pointed });
  await expect(pressed("Workspace")).toBeVisible();
  await expect(page.locator(".v-pane").first()).toBeVisible();

  // A file opened over the viewer, then the same volume pointed at again: the viewer comes back.
  await page.getByText("Config.yml").click();
  await expect(page.locator(".v-pane").first()).toBeHidden();
  await mount({ stream: idleStream(runs), pointed: { ...pointed, nonce: 2 } });
  await expect(page.locator(".v-pane").first()).toBeVisible();

  // A prediction sends no first metric: its launch alone brings its run forward.
  await page.getByRole("button", { name: "Leaderboard", exact: true }).click();
  const prediction = { ...finishedRun("trial-a", "prediction"), status: "running" };
  await mount({
    // Listed last, as the stream does with a run launched since the page opened: the tab still shows its status.
    stream: { ...idleStream([...runs, prediction]), activeRun: prediction.key, run: "trial-a", status: "running", kind: "prediction" },
    pointed: { ...pointed, nonce: 2 },
  });
  await expect(page.locator(".rtab.on")).toContainText("trial-a");
  await expect(page.locator(".rtab.on .rt-spin")).toBeVisible();
  // Its bar is there before it says how far it is, and its console sits under the bar.
  await expect(page.locator(".feed-prog-fill.wait")).toBeVisible();

  // An inspection has no run: its console tab hands over to the report when it is done.
  await page.route("**/api/scout/reports?**", (route) => route.fulfill({ json: { reports: [] } }));
  const scout = { ...idleStream(runs), run: "inspect-1", kind: "scout" };
  await expect(page.getByRole("button", { name: "Scout", exact: true })).toHaveCount(0); // no report, no tab
  await mount({ stream: { ...scout, status: "running", lines: ["reading the case"] }, pointed: { ...pointed, nonce: 2 } });
  await expect(page.locator(".rtab.on")).toContainText("inspect-1");
  await expect(page.locator(".live-strip + .feed-log")).toContainText("reading the case");
  await mount({ stream: { ...scout, status: "done" }, pointed: { ...pointed, nonce: 2 } });
  await expect(pressed("Scout")).toBeVisible();
});

test("a file of the dataset is not taken for the experiment's file of the same name", async ({ page }) => {
  await studioRoutes(page);
  await page.route("**/api/experiment?**", (route) => route.fulfill({ json: { checkpoints: [], predictions: [], jobs: [], dataset: "/data" } }));
  await page.route("**/api/browse?**", (route) => route.fulfill({ json: { dirs: [], files: ["labels.json"] } }));
  const read: string[] = [];
  page.on("request", (request) => request.url().includes("/api/experiment/file") && read.push(request.url()));
  await mount(page, "PanelProbe", { stream: idleStream() });

  await page.getByText("labels.json").click();
  await expect(page.locator(".cfg-empty")).toHaveText("Only volumes open from the dataset: labels.json");
  await page.getByText("Config.yml").click();
  await expect(page.locator(".cfg-body")).toHaveValue("Trainer: {}");
  expect(read.length).toBe(1);
});

test("a Scout observation shows the blind second reader's own words", async ({ page }) => {
  await studioRoutes(page);
  await page.route("**/api/scout/reports?**", (route) => route.fulfill({ json: { reports: [{ name: "demo" }] } }));
  const observation = { id: "o1", kind: "suspected_error", defect: "leak", severity: "minor", confidence: 0.5,
    description: "A leak past the boundary.", box_mm: null, plane: null, views: [], measurements: [], notes: [],
    second_reading: { answer: "not_visible", text: "In v005 the boundary is continuous.", views: ["v005"] } };
  await page.route("**/api/scout/report?**", (route) => route.fulfill({ json: { name: "demo", task: "segmentation",
    case: "c", image: null, truth_available: false, conclusion: null, observations: [observation], measurements: [],
    views_meta: [], usage: null, budget: null, error: null, provider: null, mode: null, report_md: "" } }));
  await mount(page, "PanelProbe", { stream: idleStream() });
  await page.getByRole("button", { name: "Scout", exact: true }).click();

  await expect(page.locator(".second-reading")).toContainText("In v005 the boundary is continuous.");
});

test("the losses of a running training are weighed, removed and added from its page", async ({ page }) => {
  await studioRoutes(page);
  const loader = "Trainer.Model.UNet.outputs_criterions.Head:Softmax.targets_criterions.SEG.criterions_loader";
  const weight = `${loader}.Dice.schedulers.Constant.value`;
  let value = 0.123456;
  let reads = 0;
  await page.route("**/api/job/settings*", (route) =>
    reads++ ? route.fulfill({ json: { ok: true, criteria: ["Dice", "FocalLoss"],
      settings: { "Trainer.it_validation": 5, [`${loader}.Dice`]: { schedulers: { Constant: { value } } } } } })
      : route.fulfill({ status: 500, json: { detail: "the session is starting" } }));
  const posted: unknown[] = [];
  await page.route("**/api/job/tunables", (route) => {
    posted.push(route.request().postDataJSON().set_parameters);
    return route.fulfill({ json: { ok: true, revision: posted.length } });
  });
  await page.goto("/tests/harness.html");
  const run = { ...finishedRun("trial-a", "train"), status: "running" };
  const mount = (run: object) =>
    page.evaluate((stream) => (window as any).__mount("PanelProbe", { stream }), {
      ...idleStream([run as never]), activeRun: "trial-a train", run: "trial-a", job: "job-7", status: "running", kind: "train" });
  await mount(run);

  const field = page.getByLabel("Weight of Dice on SEG");
  await page.getByRole("alert").getByRole("button", { name: "Retry" }).click();
  await expect(field).toHaveValue("0.123456");
  await field.focus();
  await field.blur(); // left as it was: nothing is asked
  await field.fill("0.5");
  await field.press("Enter");
  await expect(page.getByRole("status")).toContainText("Sent.");
  value = 0.5;
  await mount({ ...run, controls: [{ revision: 1, source: "studio-panel", it: 41, changes: [{ key: weight, from: 0.123456, to: 0.5 }],
    refused: null, x: 3, at: 0 }] });
  await expect(page.getByRole("status")).toHaveText("Applied at iteration 41: Dice on SEG: weight 0.1235 → 0.5");
  await expect(field).toHaveValue("0.5"); // read again from the run's config

  await page.getByLabel("Loss to add").fill("regression.MSE");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await page.getByRole("button", { name: "Remove Dice on SEG" }).click();
  await expect.poll(() => posted).toEqual([{ [weight]: 0.5 }, { [`${loader}.regression%2EMSE`]: {} }, { [`${loader}.Dice`]: null }]);
});

test("a live change reads as sent until the trainer answers it, then as what it did, on the curves too", async ({ page }) => {
  await studioRoutes(page);
  let posted: unknown = null;
  let revision = 2;
  await page.route("**/api/job/tunables", (route) => {
    posted = route.request().postDataJSON();
    return route.fulfill({ json: { ok: true, revision: ++revision } });
  });
  await page.goto("/tests/harness.html");
  const points = [1, 2, 3, 4].map((x) => ({ x, y: 0.001 }));
  const series = { "Training/Net:lr": { label: "Training", stage: "training", points, at: 0 } };
  const run = { ...finishedRun("trial-a", "train"), status: "running", series };
  const mount = (run: object, status = "running") =>
    page.evaluate((stream) => (window as any).__mount("PanelProbe", { stream }), {
      ...idleStream([run as never]), activeRun: "trial-a train", run: "trial-a", job: "job-7", status, kind: "train" });
  await mount(run);

  // The value in force is the one the field shows before anything is typed.
  const rate = page.getByLabel("Learning rate");
  await expect(rate).toHaveAttribute("placeholder", "0.001");
  await rate.fill("0.0005");
  await page.getByRole("button", { name: "Apply", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Sent.");
  expect(posted).toEqual({ session: "S", job: "job-7", lr: 0.0005 });
  await expect(page.locator(".ctl-log li")).toHaveCount(0);

  const answer = { revision: 3, source: "studio-panel", it: 240, changes: [{ key: "lr", from: 0.001, to: 0.0005 }],
    refused: null, x: 3, at: 0 };
  await mount({ ...run, controls: [answer] });
  await expect(page.getByRole("status")).toHaveText("Applied at iteration 240: learning rate 0.001 → 0.0005");
  await expect(page.locator(".ctl-log li")).toContainText("learning rate 0.001 → 0.0005");
  await expect(page.locator(".ctl-log li")).toContainText("by studio-panel"); // the change names who sent it
  await expect(page.locator(".mspark .mark")).toHaveCount(1);

  // A request the run never answered is not taken for applied.
  page.once("dialog", (dialog) => dialog.accept());
  await page.getByRole("button", { name: "End after this epoch" }).click();
  await expect(page.getByRole("status")).toContainText("Sent.");
  expect(posted).toEqual({ session: "S", job: "job-7", stop_after_epoch: true });
  await mount({ ...run, status: "done", controls: [answer] }, "done");
  await expect(page.getByRole("status")).toHaveText("Not applied: the run ended first");
});

test("the cases lead with the worst, and a menu on a case, a run or a file acts on it", async ({ page }) => {
  await studioRoutes(page);
  await page.route("**/api/evaluations?**", (route) => route.fulfill({ json: { runs: [{ run: "trial-a", split: "TRAIN",
    metrics: [{ name: "Dice", direction: "max", mean: 0.6, "50pc": 0.7 }],
    case_rows: [{ case: "good", values: { Dice: 0.9 } }, { case: "bad", values: { Dice: 0.3 } }] }] } }));
  const runs = [finishedRun("trial-a", "evaluation"), finishedRun("trial-a", "train")];
  await mount(page, "PanelProbe", { stream: idleStream(runs) });
  const menu = page.getByRole("menu");
  const asked = page.locator("#asked");

  // The run's menu offers the workflow it is ready for: nothing was predicted, so nothing to evaluate.
  const tab = page.getByRole("button", { name: /trial-a/ });
  await tab.click({ button: "right" });
  await expect(menu.getByRole("menuitem")).toHaveText(["Predict with it", "Resume its training", "Delete the whole run…"]);
  await page.keyboard.press("Escape");
  await expect(menu).toHaveCount(0);

  await tab.click();
  await page.locator(".run-tab", { hasText: "evaluation" }).click();
  await expect(page.getByRole("columnheader", { name: "median" })).toBeVisible();
  await expect(page.getByRole("cell", { name: "0.7000" })).toBeVisible();
  await page.getByText(/Per case/).click();
  await expect(page.locator(".evcase-wrap summary")).toContainText("worst first");
  await expect(page.locator(".evcase")).toHaveText(["bad", "good"]);

  // A request for the assistant goes out as a sentence that names the case.
  await page.getByRole("button", { name: "Actions on bad" }).click();
  await menu.getByRole("menuitem", { name: "Inspect with Scout" }).click();
  await expect(asked).toHaveText("Inspect the prediction of case bad of run trial-a with Scout.");

  // A file: the first volume opens, the second goes beside it from its menu.
  await page.getByRole("button", { name: "Workspace", exact: true }).click();
  await page.getByText("ct.nii.gz").click({ button: "right" });
  await expect(menu.getByRole("menuitem", { name: "Open beside the current volume" })).toBeDisabled();
  await menu.getByRole("menuitem", { name: "Inspect with Scout" }).click();
  await expect(asked).toHaveText("Inspect this result with Scout: /workspace/ct.nii.gz");
  await page.getByText("Config.yml").click({ button: "right" });
  await expect(menu.getByRole("menuitem")).toHaveText(["Open", "Ask the assistant about it"]);
});

test("Browse files opens again on a second click, and a case opens where its own run predicted it", async ({ page }) => {
  await studioRoutes(page);
  const held: Record<string, string> = { "Statistics/trial-a": "Config.yml", "AppPipelines/MR-1/Output/P000": "sCT.nii.gz" };
  await page.route("**/api/experiment/ls?**", (route) => {
    const name = held[new URL(route.request().url()).searchParams.get("path") ?? ""];
    return route.fulfill({ json: { root: "/workspace", dirs: [], files: name ? [{ name }] : [], unlisted: name ? 3 : 0 } });
  });
  await page.route("**/files/volume**", (route) => route.fulfill({ status: 200, contentType: "application/gzip", body: tinyNifti() }));
  await page.route("**/api/evaluations?**", (route) => route.fulfill({ json: { runs: [{ run: "MR-1", split: "TRAIN",
    metrics: [{ name: "Dice", direction: "max", mean: 0.6 }], case_rows: [{ case: "P000", values: { Dice: 0.6 } }] }] } }));
  const app = "AppPipelines/MR-1";
  await mount(page, "PanelProbe", { stream: idleStream([
    finishedRun("trial-a", "train"),
    { ...finishedRun("Synth", "evaluation"), base: `${app}/Evaluations/Synth` },
    { ...finishedRun("Synth", "prediction"), base: `${app}/Predictions/Synth`, data: `${app}/Output` },
  ]) });

  let read = 0;
  page.on("request", (request) => (read += Number(request.url().includes("/api/experiment/file"))));
  for (const times of [1, 2]) {
    await page.getByRole("button", { name: /trial-a/ }).click();
    await page.getByRole("button", { name: /Browse files/ }).click();
    await expect.poll(() => read).toBe(times);
  }

  await page.getByRole("button", { name: /Synth/ }).click();
  await page.locator(".run-tab", { hasText: "evaluation" }).click();
  await page.getByText(/Per case/).click();
  await page.locator(".evcase", { hasText: "P000" }).click();
  await expect.poll(async () => JSON.parse((await page.locator("#volumes").textContent()) ?? "{}").path).toBe(`/workspace/${app}/Output/P000/sCT.nii.gz`);
});

test("a refused validation and a leaderboard that failed say why", async ({ page }) => {
  await studioRoutes(page);
  await page.route("**/api/leaderboard?**", (route) => route.fulfill({ json: { ok: false, detail: "Metric_TRAIN.json is damaged" } }));
  await page.route("**/api/job/validate", (route) => route.fulfill({ json: { ok: false, detail: "no running training job" } }));
  const run = { ...finishedRun("trial-a", "train"), status: "running" };
  await mount(page, "PanelProbe", { stream: { ...idleStream([run, finishedRun("trial-b", "train")]), activeRun: run.key, run: "trial-a", status: "running", kind: "train" } });

  await page.getByRole("button", { name: "Validate now" }).click();
  await expect(page.locator(".rtab-note")).toHaveText("no running training job");
  await page.getByRole("button", { name: "Leaderboard", exact: true }).click();
  await expect(page.locator(".lb .empty")).toHaveText("Metric_TRAIN.json is damaged");
});
