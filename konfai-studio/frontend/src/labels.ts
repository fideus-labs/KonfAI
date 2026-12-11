// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fideus Labs LLC

export type LabelColours = { R: number[]; G: number[]; B: number[]; A: number[]; I: number[] };

const channel = (hue: number, saturation: number, value: number, n: number) => {
  const k = (n + hue * 6) % 6;
  return Math.round(255 * value * (1 - saturation * Math.max(0, Math.min(k, 4 - k, 1))));
};

// One colour per label, 0 left transparent, or null when the voxels are an image. No file says which it
// holds, so the voxels do: a label map has at most 256 whole values from 0 up and its labelled voxels sit
// in runs. An 8-bit image passes the first test and fails the second.
export function labelColours(voxels: ArrayLike<number> | undefined): LabelColours | null {
  if (!voxels) return null;
  const seen = new Uint8Array(65536);
  let distinct = 0;
  let max = 0;
  let labelled = 0;
  let inRun = 0;
  for (let i = 0; i < voxels.length; i++) {
    const v = voxels[i];
    if (v < 0 || v > 65535 || v !== (v | 0)) return null;
    if (!seen[v]) {
      seen[v] = 1;
      if (++distinct > 256) return null;
      max = Math.max(max, v);
    }
    if (v) {
      labelled++;
      if (voxels[i - 1] === v || voxels[i + 1] === v) inRun++;
    }
  }
  if (!labelled || inRun < 0.8 * labelled) return null;
  const ids = Array.from({ length: max + 1 }, (_, i) => i);
  // The golden ratio spreads the hues, so two neighbouring ids never look alike.
  const colour = (n: number) => ids.map((i) => (i ? channel((i * 0.618034) % 1, i % 2 ? 0.8 : 0.55, i % 3 ? 1 : 0.85, n) : 0));
  return { R: colour(5), G: colour(3), B: colour(1), A: ids.map((i) => (i ? 255 : 0)), I: ids };
}
