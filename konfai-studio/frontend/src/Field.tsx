// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef } from "react";

// The start page's ground: a regular grid bent by a smooth field, as a registration bends one image onto
// another, lit by diagonal beams that run from gray where the light is faint, through blue, to orange at
// their cores. The grid drifts and the beams sweep slowly; it stands still when motion is reduced, and
// draws nothing while its pane is hidden.
const BEAMS: [number, number, number][] = [
  [-0.3, 0.03, 0.55],
  [-0.14, 0.036, 0.9],
  [0.02, 0.032, 1],
  [0.17, 0.038, 0.8],
  [0.31, 0.03, 0.5],
];

type Rgb = [number, number, number];

function tints(el: Element): Rgb[] {
  // The three colours come from the stylesheet, so the palette is set in one place.
  const probe = document.createElement("span");
  el.appendChild(probe);
  const read = (name: string): Rgb => {
    probe.style.color = `var(${name})`;
    const m = getComputedStyle(probe).color.match(/[\d.]+/g) ?? ["128", "128", "128"];
    return [Number(m[0]), Number(m[1]), Number(m[2])];
  };
  const out = [read("--gray"), read("--blue-glow"), read("--orange")];
  probe.remove();
  return out;
}

export default function Field() {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const g = canvas?.getContext("2d");
    if (!canvas || !g) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const colours = tints(canvas.parentElement ?? document.body);
    const tint = (v: number): Rgb => {
      const i = v < 0.5 ? 0 : 1;
      const t = v < 0.5 ? 2 * v : 2 * v - 1;
      return colours[i].map((c, k) => Math.round(c + (colours[i + 1][k] - c) * t)) as Rgb;
    };
    let frame = 0;
    let shown = -Infinity;
    let w = 0;
    let h = 0;

    const draw = (time: number) => {
      if (!still) frame = requestAnimationFrame(draw);
      if (time - shown < 40 || !canvas.offsetParent) return; // 25 frames a second at most, none out of sight
      shown = time;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.clientWidth !== w || canvas.clientHeight !== h) {
        w = canvas.clientWidth;
        h = canvas.clientHeight;
        canvas.width = w * ratio;
        canvas.height = h * ratio;
      }
      if (!w || !h) return;
      const t = still ? 0 : time / 1000;
      const size = Math.hypot(w, h);
      const sweep = still ? 0 : 0.03 * Math.sin(0.12 * t);
      const light = (x: number, y: number) => {
        const u = (x - 0.5 * w - y + 0.4 * h) / Math.SQRT2 / size - sweep;
        const v = (x - 0.5 * w + y - 0.4 * h) / Math.SQRT2 / size;
        const beams = BEAMS.reduce((a, [c, s, k]) => a + k * Math.exp(-((u - c) ** 2) / (2 * s * s)), 0);
        return Math.min(1, beams * Math.exp(-(v * v) / 0.1));
      };
      // the grid fades behind the words
      const clear = (x: number, y: number) =>
        1 - 0.86 * Math.exp(-(((x - 0.4 * w) / (0.44 * w)) ** 2 + ((y - 0.3 * h) / (0.2 * h)) ** 2));
      const bend = (x: number, y: number): [number, number] => [
        x + 18 * Math.sin(y / 97 + 0.25 * t) + 8 * Math.sin((x + y) / 173 - 0.18 * t),
        y + 18 * Math.cos(x / 113 - 0.22 * t),
      ];
      const N = 16;
      const paths = Array.from({ length: N }, () => new Path2D());
      for (const along of [true, false]) {
        for (let line = -40; line < (along ? h : w) + 40; line += 28) {
          let last: [number, number] | null = null;
          for (let s = -40; s <= (along ? w : h) + 40; s += 12) {
            const [x, y] = along ? bend(s, line) : bend(line, s);
            if (last) {
              const b = Math.min(N - 1, Math.floor(light(x, y) * clear(x, y) * N));
              paths[b].moveTo(last[0], last[1]);
              paths[b].lineTo(x, y);
            }
            last = [x, y];
          }
        }
      }
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      g.clearRect(0, 0, w, h);
      g.lineWidth = 1;
      paths.forEach((path, b) => {
        const v = (b + 0.5) / N;
        g.strokeStyle = `rgba(${tint(v).join(",")},${0.05 + 0.9 * v})`;
        g.stroke(path);
      });
    };
    frame = requestAnimationFrame(draw);
    // A still drawing has no loop to notice the pane being resized or shown again.
    const resized = new ResizeObserver(() => {
      if (still) {
        shown = -Infinity;
        requestAnimationFrame(draw);
      }
    });
    resized.observe(canvas);
    return () => {
      cancelAnimationFrame(frame);
      resized.disconnect();
    };
  }, []);

  return <canvas ref={ref} className="field" aria-hidden="true" />;
}
