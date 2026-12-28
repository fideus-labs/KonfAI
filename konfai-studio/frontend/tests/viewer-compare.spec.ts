// SPDX-License-Identifier: Apache-2.0
import { expect, test, type Page } from "@playwright/test";
import { tinyNifti } from "./nifti";
import { idleStream, studioRoutes, mount } from "./studio-fixtures";

async function volumes(page: Page): Promise<{ path: string | null; compare: string | null }> {
  return JSON.parse((await page.locator("#volumes").textContent()) ?? "{}");
}

test("comparing, a tree click fills the pane last clicked, either one", async ({ page }) => {
  await studioRoutes(page);
  await page.route("**/api/experiment/ls?**", (route) =>
    route.fulfill({ json: { root: "/workspace", dirs: [], files: ["a", "b", "c"].map((n) => ({ name: `${n}.nii.gz` })) } }),
  );
  const volume = tinyNifti();
  await page.route("**/files/volume**", (route) =>
    route.fulfill({ status: 200, contentType: "application/gzip", body: volume }),
  );
  await mount(page, "PanelProbe", { stream: idleStream() });

  await page.getByText("a.nii.gz").click();
  await page.getByRole("button", { name: "Compare" }).click();
  const [paneA, paneB] = [page.locator(".v-pane").nth(0), page.locator(".v-pane").nth(1)];
  await expect(paneB).toHaveClass(/target/); // a fresh compare fills its empty second pane

  await page.getByText("b.nii.gz").click();
  await expect.poll(() => volumes(page)).toEqual({ path: "/workspace/a.nii.gz", compare: "/workspace/b.nii.gz" });

  await paneA.click();
  await expect(paneA).toHaveClass(/target/);
  await expect(paneB).not.toHaveClass(/target/);
  await page.getByText("c.nii.gz").click();
  await expect.poll(() => volumes(page)).toEqual({ path: "/workspace/c.nii.gz", compare: "/workspace/b.nii.gz" });

  await paneB.click();
  await page.getByText("a.nii.gz").click();
  await expect.poll(() => volumes(page)).toEqual({ path: "/workspace/c.nii.gz", compare: "/workspace/a.nii.gz" });

  // On a phone the two views are one above the other.
  await page.setViewportSize({ width: 390, height: 844 });
  const [a, b] = [await paneA.boundingBox(), await paneB.boundingBox()];
  expect(b!.y).toBeGreaterThanOrEqual(a!.y + a!.height);

  // Closing Compare lets the second view go: it stops listening to the window, and the first no longer draws it.
  const views = () => page.evaluate(() => {
    const [first, second] = (window as any).__views;
    return { listens: !!second.resizeEventListener, drawn: first.otherNV.length };
  });
  expect(await views()).toEqual({ listens: true, drawn: 1 });
  await page.getByRole("button", { name: "Compare" }).click();
  await expect.poll(views).toEqual({ listens: false, drawn: 0 });
});
