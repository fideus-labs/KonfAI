// SPDX-License-Identifier: Apache-2.0
import { expect, test } from "@playwright/test";
import { tinyNifti } from "./nifti";
import { mount } from "./studio-fixtures";

test("a stale volume load neither replaces nor clears the newer selection", async ({ page }) => {
  // The first request is slow and fails; the second is fast and succeeds. NiiVue mutates its volume
  // list as a load settles, so the old bug put the stale outcome on screen: its failure cleared the
  // newer volume, and its success renamed it.
  const volume = tinyNifti();
  await page.route("**/files/volume**", async (route) => {
    const path = new URL(route.request().url()).searchParams.get("path") ?? "";
    if (path.includes("slow")) {
      await new Promise((r) => setTimeout(r, 1500));
      return route.abort("failed");
    }
    return route.fulfill({ status: 200, contentType: "application/gzip", body: volume });
  });
  await mount(page, "Viewer", { path: "/data/slow.nii.gz" });
  await page.waitForTimeout(200);
  await page.evaluate(() => (window as any).__mount("Viewer", { path: "/data/fast.nii.gz" }));

  await expect(page.locator(".v-dims")).not.toHaveText("", { timeout: 10_000 });
  await page.waitForTimeout(2000); // past the stale request's failure
  await expect(page.locator(".v-failed")).toHaveCount(0);
  await expect(page.locator(".v-dims")).not.toHaveText("");
});

test("a failed load says which file failed and shows no stale volume", async ({ page }) => {
  // Bytes that are not a volume: the reader rejects them, the way it rejects a missing or foreign file.
  // It takes a header without its pixels for a volume.
  const header = "NDims = 3\nDimSize = 2 2 2\nElementSpacing = 1 1 1\nElementType = MET_UCHAR\nElementDataFile = CT.raw\n";
  await page.route("**/files/volume**", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/octet-stream",
      body: route.request().url().includes(".mhd") ? header : "not a volume",
    }),
  );
  for (const name of ["missing.nii.gz", "CT.mhd"]) {
    await mount(page, "Viewer", { path: `/data/${name}` });
    await expect(page.locator(".v-failed")).toContainText(name, { timeout: 10_000 });
    await expect(page.locator(".v-dims")).toHaveCount(0);
  }
  await page.route("**/files/volume**", (route) =>
    route.fulfill({ status: 415, json: { detail: "MR.mhd must name one .raw file of its own folder, not ../MR.raw" } }),
  );
  await mount(page, "Viewer", { path: "/data/MR.mhd" });
  await expect(page.locator(".v-failed")).toContainText("not ../MR.raw", { timeout: 10_000 });
});

test("a Go-to focus is dropped when another volume is picked before its own has loaded", async ({ page }) => {
  // The requested volume is slow and another one is picked meanwhile: the old check took whichever volume
  // loaded and put the first one's point on it.
  const volume = tinyNifti();
  await page.route("**/files/volume**", async (route) => {
    if (route.request().url().includes("slow")) await new Promise((r) => setTimeout(r, 1000));
    return route.fulfill({ status: 200, contentType: "application/gzip", body: volume });
  });
  const focus = { mm: [-2, -3, 4], nonce: 1, path: "/data/slow.nii.gz" };
  await mount(page, "Viewer", { path: focus.path, focus });
  await page.waitForTimeout(200);
  await page.evaluate((focus) => (window as any).__mount("Viewer", { path: "/data/other.nii.gz", focus }), focus);
  await expect(page.locator(".v-dims")).not.toHaveText("", { timeout: 10_000 });
  const crosshair = () => page.evaluate(() => Array.from((window as any).__nv.scene.crosshairPos as number[]));
  expect(await crosshair()).toEqual([0.5, 0.5, 0.5]);

  // A focus into the volume on screen still lands.
  const here = { ...focus, nonce: 2, path: "/data/other.nii.gz" };
  await page.evaluate((focus) => (window as any).__mount("Viewer", { path: focus.path, focus }), here);
  await expect.poll(crosshair).not.toEqual([0.5, 0.5, 0.5]);
});
