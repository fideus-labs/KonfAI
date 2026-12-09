// SPDX-License-Identifier: Apache-2.0
import { expect, test } from "@playwright/test";
import { studioRoutes } from "./studio-fixtures";

const picture = '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="100"/>';

test("the gallery draws one card per repository from what its files say, and acts on the app picked", async ({ page }) => {
  const app = (repo: string, name: string, more = {}) => ({ ref: `${repo}:${name}`, source: "hf", repo, app_name: name, ...more });
  const apps = [
    app("lab/seg", "small", { task: "segmentation", short_description: "Ten organs." }),
    app("lab/seg", "large", { task: "segmentation", short_description: "All of them.", preview: "/api/apps/picture?ref=large" }),
    app("me/mine", "thing", { preview: "/api/apps/picture?ref=lost" }),
  ].map((a) => (a.repo === "lab/seg" ? { ...a, repo_card: { title: "Lab Seg", short_description: "Organs of a CT." } } : a));
  const posted: string[] = [];
  await studioRoutes(page);
  await page.route("**/api/apps?**", (route) => route.fulfill({ json: { ok: true, apps, added: ["me/mine"] } }));
  await page.route("**/api/apps/picture?**", (route) =>
    route.request().url().includes("lost") ? route.fulfill({ status: 404 }) : route.fulfill({ contentType: "image/svg+xml", body: picture }),
  );
  await page.route("**/api/apps/*register", (route) => {
    posted.push(`${route.request().url().split("/").pop()} ${route.request().postDataJSON().ref}`);
    return route.fulfill({ json: { ok: true, apps, added: ["me/mine"] } });
  });
  await page.goto("/");
  await page.locator(".apps-btn").first().click();

  const [seg, mine] = [page.getByRole("article").nth(0), page.getByRole("article").nth(1)];
  await expect(page.getByRole("article")).toHaveCount(2);
  await expect(seg.getByRole("heading")).toHaveText("Lab Seg");
  await expect(seg).toContainText("All of them."); // the app with a picture comes first
  await expect(seg).toHaveClass(/wide/); // a picture wider than 2:1 is a whole body
  await expect(mine.getByRole("heading")).toHaveText("mine");
  await expect(mine.locator(".word")).toContainText("thing"); // no picture that loads: the app's name
  await expect(seg.getByRole("button", { name: "Remove" })).toHaveCount(0); // the catalogue's own source

  page.once("dialog", (dialog) => dialog.accept());
  await mine.getByRole("button", { name: "Remove" }).click();
  await page.getByRole("button", { name: "+ Add source" }).click();
  await page.keyboard.type("you/apps");
  await page.keyboard.press("Enter");
  await expect.poll(() => posted).toEqual(["unregister me/mine", "register you/apps"]);

  await page.getByRole("button", { name: "Segmentation" }).click();
  await expect(page.getByRole("article")).toHaveCount(1);
  await seg.getByRole("button", { name: "small" }).click();
  await expect(seg).toContainText("Ten organs.");
  await expect(seg.locator(".scan img")).toHaveCount(2); // an app without a picture keeps its repository's
  await seg.getByRole("button", { name: "Use →" }).click();
  await expect(page.locator(".zoo.gallery")).toHaveCount(0);
});
