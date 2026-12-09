// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fideus Labs LLC

import { expect, test } from "@playwright/test";
import { labelColours } from "../src/labels";

test("a label map gets one colour per label and an image gets none", () => {
  const labels = Uint8Array.from({ length: 4096 }, (_, i) => (i < 1024 ? 0 : i < 2048 ? 1 : i < 3072 ? 2 : 41));
  const table = labelColours(labels)!;
  expect(table.I).toHaveLength(42);
  expect(table.A[0]).toBe(0);
  const rgb = (id: number) => [table.R[id], table.G[id], table.B[id]];
  expect(rgb(1)).not.toEqual(rgb(2));
  expect(rgb(41)).not.toEqual([0, 0, 0]);

  expect(labelColours(Int16Array.from({ length: 4096 }, (_, i) => (i % 7) - 1024))).toBeNull(); // a CT
  expect(labelColours(Float32Array.from({ length: 4096 }, (_, i) => i / 7))).toBeNull();
  expect(labelColours(Uint8Array.from({ length: 4096 }, (_, i) => (i * 37) % 251))).toBeNull(); // an 8-bit image
  expect(labelColours(new Uint8Array(4096))).toBeNull(); // nothing labelled
  expect(labelColours(Float32Array.from({ length: 4096 }, (_, i) => (i < 2048 ? 0 : 3)))).not.toBeNull(); // whole floats
});
