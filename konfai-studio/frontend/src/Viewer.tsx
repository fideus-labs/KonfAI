// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import { Niivue } from "@niivue/niivue";
import { failure, postJson } from "./api";
import { ExpandIcon } from "./icons";
import { labelColours } from "./labels";
import type { MenuItem } from "./Menu";

// The 3D Slicer mark, inlined so the button needs no asset and no network. 3D Slicer is a trademark
// of its project; shown here to name the application this hands the volume over to.
const SLICER_MARK = "data:image/webp;base64,UklGRv4EAABXRUJQVlA4WAoAAAAQAAAAIwAAIwAAQUxQSIABAAABkGttu2k735xz7xOjTLpkd7Ft25VtdE5uICM3wNpJxc62bbNzMvF/xeLMFUTEBCDTAHrQlnOfgz3Rt03bNu1qKK40mqy8JkyVv//+2PtVqAIamP2CpA9CBiaf1xUxaL6PdIGZIl6eFNFofZcuMHfg0/raaK0yNFq9pGPBwCfIrXTTu3Qs/vv0qVMnT/eCThjsoWPpk2EAGEyjY6nee+vHpagGLySUQzJwUqVepWKwgI4RBiOpL4svT7htxarlq0d0dYx/fDN9FO/cX7f/OEMUkp4HX1DiHfrJ6J77GD/wvMQj7Y//QZ5RYgm/HWGIFXhxPX0sz60dLWOLDFLnxMcJcreKmYzkuRqq3iMJMYK8b6oMxtLFsJwJA4NdtOU5HoIBlGlwma4sxwfNtQKg0eI+bTmWr2rQSGq0vEgfigXHuzUYpGs03EF6L7mCI3c3h0G2BibeJumDJCR4ko+nAxp5lUF19sm/zGnPL2oIrVDQAOi05vCT78Kfz45v6g7AIBNWUDggWAMAAPARAJ0BKiQAJAA+PRyLRCIhoROVJCADxLMAU6PjxHfbuGLeq7UeYDHL/QA8p72Rv3Iron4udaD4W9aMmu99rgdED+17zv/AehNp2P1V9e7/C8xPy//wf7b8BX8k/oH93/N3+3fKr1G36zFEj+CfKJ4Srmqwk6efhqGKbAKWuBuXMlU+Kw2+k55WSRJl5Ex6f5FswKah1lDgAP75yFUGAPoQZSsy4D/gwaO/74yWMIJ3uzU8Q99Nz3zV7UndAmPOkqTMGih8sZtqVbrkfXbsmtdoIDj9/yhx3zHPGp739nZPS5TfB/KpH1RdLDs9azs2Wk4vwlHCq0bUnSiVqk6tvrRCcxYlNe/99aE1bif54UCm4EPKbRLMPNWf9zSAiUC1P05443NzFrvZnuNgzxR8+AFk9bHGcVy7n3WRTuEP/eznu+tUI0mpr/ct45N56wMnxe3C+f+SSIH+SEaQmZDLCV2ICm3f4PlF0VeSgPx6StoIngqvyHzXMv+a1/5bI7MB40QLbkjzVry9NoFzEh9fvOvMzqzkEJj9/YGJkJ6UMMkY+6ZQH/IC+9WB+J2r4f9cf8Uo96lPAE+l1W3aty63k0gPwRUKIX+aCGhM8O+fitNlCjp8URdcXzrrIP2z8zVZiMr3nBzqVaw54GvznqnUrJ+/+h1qbwTC1WkmxEqvapBtnXGy+enAvuh36gev51I1Ye9x+XVv7h3dO9a+eT/6COImcvDYbEeiYkaGick1PPEgq88QSm2S5gAbIg+a6w1eD1Ugeizdhy8y9nn8JSZ1CLCu+OXlcX+k2t0wVkwuqCHGb9E2gG0lWcUaAYmdjGAcNuMD/pOxE8DhXIKZn2Ceei5DdzbSNHZogzR/38WEWoHj+Hz7ras/u7q/nSsvXgztRvZzFcBVYv2souHMa/y+0CY57aHxi94/+QPH+PMIr5javcKnBCsSFgYi0gsHr2sI0a755CsCU0x+BHLEp9C+RbmD671ozy3NJUOAQg+wBswdGYno0/3AWPPwrnxnis6JgEQr0B9lHJHXeXLTL/7c5NON2//6COQ5uw8FMTaiZE14LWNqVpCdtlAj/fWd9DXh5p+9X2Ydq9+sC0yeXALAM30FwHTWrQviKngLyGt/nxe0N/860Q4AAAA=";

// The loaded volume's voxel grid + spacing, e.g. "256×256×180 · 1.0×1.0×1.0 mm".
function dimsLabel(nv: Niivue | null): string {
  const img = nv?.volumes?.[0];
  if (!img?.hdr) return "";
  const d = img.hdr.dims;
  const p = img.hdr.pixDims;
  const grid = `${d[1]}×${d[2]}×${d[3]}`;
  const mm = p ? ` · ${p[1].toFixed(2)}×${p[2].toFixed(2)}×${p[3].toFixed(2)} mm` : "";
  return grid + mm;
}

const volumeUrl = (path: string) => `/files/volume?path=${encodeURIComponent(path)}`;

// A point (mm, LPS) to put the crosshair on, in the volume at `path`.
export type Focus = { mm: [number, number, number]; nonce: number; path: string };

// One NiiVue canvas that follows a path prop. Reused for the primary view and the compare pane; `onReady`
// hands the instance up so the two panes can be crosshair/zoom-coupled.
function Canvas({
  path,
  onDims,
  onReady,
  onLoaded,
}: {
  path: string | null;
  onDims?: (d: string) => void;
  onReady?: (nv: Niivue) => void;
  onLoaded?: (nv: Niivue) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const nvRef = useRef<Niivue | null>(null);
  const [failed, setFailed] = useState<{ name: string; why?: string } | null>(null);

  useEffect(() => {
    const nv = new Niivue({ backColor: [0.035, 0.08, 0.09, 1], show3Dcrosshair: true });
    nvRef.current = nv;
    nv.attachToCanvas(canvasRef.current!);
    onReady?.(nv);
    return () => {
      nvRef.current = null;
      nv.cleanup(); // its listeners on the window would keep it, its volume and its WebGL context
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadSeqRef = useRef(0);
  const loadChainRef = useRef<Promise<unknown>>(Promise.resolve());

  useEffect(() => {
    const nv = nvRef.current;
    if (!nv || !path) return;
    const name = path.split("/").pop() || "volume.nii.gz";
    const seq = ++loadSeqRef.current;
    setFailed(null);
    // Loads run one after another on a single chain, and only the latest request applies its
    // outcome: NiiVue mutates its volume list as a load resolves, so a request that finished after
    // a newer one put its volume on screen under the newer name, and its failure cleared the newer
    // selection. A request superseded before it started is never fetched.
    // A file the reader cannot parse is reported through NiiVue's error handler, and the load
    // promise may never settle: the handler fails this request, when it is still the latest.
    const fail = async () => {
      if (seq !== loadSeqRef.current) return;
      // Leaving the previous volume on screen under a name that failed reads as a successful load.
      for (const loaded of [...nv.volumes]) nv.removeVolume(loaded);
      onDims?.("");
      setFailed({ name });
      const answer = await fetch(volumeUrl(path)); // NiiVue drops the reason the server gives
      const why = answer.ok ? void answer.body?.cancel() : (await failure(answer)).message;
      if (seq === loadSeqRef.current) setFailed({ name, why });
    };
    nv.onError = fail;
    loadChainRef.current = loadChainRef.current
      .catch(() => undefined)
      .then(() => {
        if (seq !== loadSeqRef.current) return;
        return nv
          .loadVolumes([{ url: volumeUrl(path), name }])
          .then(() => {
            // NiiVue reports a file it cannot read through its error handler and resolves all the
            // same: a load that landed no volume, or no pixels, under the requested name failed.
            const volume = nv.volumes.find((v) => v.name === name);
            if (!volume?.img?.length) throw new Error(`no volume loaded from ${name}`);
            if (seq === loadSeqRef.current) {
              const d = volume.hdr?.dims;
              // One value per voxel: a colour image holds three and is never a label map.
              const colours = d && volume.img?.length === d[1] * d[2] * d[3] ? labelColours(volume.img) : null;
              if (colours) volume.setColormapLabel(colours);
              nv.setInterpolation(!!colours); // a label is a name: never blended with its neighbour's
              nv.updateGLVolume();
              onDims?.(dimsLabel(nv));
              onLoaded?.(nv);
            }
          })
          .catch(fail);
      });
  }, [path, onDims]);

  return (
    <div className="canvas-wrap">
      <canvas ref={canvasRef} />
      {failed && (
        <div className="v-failed">
          <p>
            Could not open <b>{failed.name}</b>.{" "}
            {failed.why ||
              "The file may be missing, or in a format the viewer does not read (NIfTI, MHA/MHD, NRRD, DICOM)."}
          </p>
        </div>
      )}
    </div>
  );
}

export type PaneId = "a" | "b";

export default function Viewer({
  path,
  onPathChange,
  comparePath,
  onComparePathChange,
  compareMode,
  onCompareModeChange,
  compareTarget = "b",
  onCompareTargetChange,
  focus,
  scout,
}: {
  path: string | null;
  focus?: Focus | null;
  onPathChange: (p: string) => void;
  comparePath?: string | null;
  onComparePathChange?: (p: string) => void;
  compareMode?: boolean;
  onCompareModeChange?: (on: boolean) => void;
  compareTarget?: PaneId; // the pane a tree click fills while comparing
  onCompareTargetChange?: (pane: PaneId) => void;
  scout?: MenuItem; // have Scout inspect what is loaded: a request to the assistant, shown as a button
}) {
  const [field, setField] = useState("");
  const [field2, setField2] = useState("");
  const [dims, setDims] = useState("");
  const [dims2, setDims2] = useState("");
  const [full, setFull] = useState(false);
  const [slicerNote, setSlicerNote] = useState("");
  const compare = !!compareMode; // explicit toggle: when on, a second pane opens beside the first
  // A pointer landing in a pane makes it the target, like the focused group of a split editor. Capture,
  // so NiiVue still gets the same click for its crosshair.
  const paneProps = (pane: PaneId) => ({
    className: compare && compareTarget === pane ? "v-pane target" : "v-pane",
    onPointerDownCapture: compare ? () => onCompareTargetChange?.(pane) : undefined,
  });
  const targetBadge = <span className="v-target">Tree clicks load here</span>;
  const nvA = useRef<Niivue | null>(null);
  const nvB = useRef<Niivue | null>(null);
  // A focus is applied when it arrives and again when a volume finishes loading: the volume it points into is
  // usually still being fetched when the request comes in (a "Go to" that also loads the image). The point is
  // converted through the volume on screen, so nothing is applied before the requested path has loaded, and a
  // focus is dropped once another volume is picked: its point is not in that one.
  const pendingFocus = useRef<Focus | null>(null);
  const appliedFocus = useRef(0);
  const applyFocus = (nv: Niivue | null) => {
    const wanted = pendingFocus.current;
    if (!nv || !wanted || appliedFocus.current === wanted.nonce) return;
    if (wanted.path !== path) {
      pendingFocus.current = null;
      return;
    }
    if (nv.volumes[0]?.url !== volumeUrl(path)) return;
    // Scout speaks ITK's LPS; NiiVue's world is RAS: flip x and y.
    const ras = [-wanted.mm[0], -wanted.mm[1], wanted.mm[2]];
    try {
      nv.scene.crosshairPos = nv.mm2frac(ras as unknown as Parameters<Niivue["mm2frac"]>[0]);
      nv.drawScene();
      appliedFocus.current = wanted.nonce;
    } catch {
      // a volume without a world transform: the crosshair stays where it was
    }
  };
  useEffect(() => {
    pendingFocus.current = focus ?? null;
    applyFocus(nvA.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus?.nonce]);

  // Link the two panes so panning/scrolling/zooming one drives the other (crosshair + 3D view).
  const couple = () => {
    if (nvA.current && nvB.current) {
      nvA.current.broadcastTo(nvB.current, { "2d": true, "3d": true });
      nvB.current.broadcastTo(nvA.current, { "2d": true, "3d": true });
    }
  };

  const second = compare && !!comparePath;
  useEffect(() => {
    if (second) return;
    nvA.current?.broadcastTo([]); // the pane that closed is no longer drawn with the first one
    nvB.current = null;
  }, [second]);

  useEffect(() => {
    if (path) setField(path);
  }, [path]);
  useEffect(() => {
    setField2(comparePath ?? "");
  }, [comparePath]);

  // Hand the loaded volume(s) over to 3D Slicer: into the running instance when its Web Server module
  // listens, else by launching Slicer on them. Same machine, same paths: nothing is copied.
  async function openInSlicer() {
    const paths = [path, compare ? comparePath : null].filter(Boolean);
    if (paths.length === 0) return;
    setSlicerNote("…");
    try {
      const d = await postJson("/api/slicer/open", { paths });
      setSlicerNote(d.ok ? (d.via === "webserver" ? "sent to Slicer ✓" : "starting Slicer…") : d.detail || "failed");
    } catch {
      setSlicerNote("failed");
    }
    window.setTimeout(() => setSlicerNote(""), 6000);
  }

  // Escape leaves fullscreen: the whole app is covered while it's on.
  useEffect(() => {
    if (!full) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setFull(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [full]);

  return (
    <section className={full ? "pane viewer fullscreen" : "pane viewer"}>
      <div className="pane-head">
        Viewer <span className="accent">· NiiVue</span>
        {dims && (
          <span className="v-dims" title={dims}>
            {dims}
          </span>
        )}
        <span className="v-tools">
          {slicerNote && <span className="v-note">{slicerNote}</span>}
          <button
            className="v-btn"
            onClick={openInSlicer}
            disabled={!path}
            title="Open the loaded volume(s) in 3D Slicer (the running instance if its Web Server listens, else a new one)"
          >
            <img className="v-mark" src={SLICER_MARK} alt="" />
            3D Slicer
          </button>
          {scout && (
            <button className="v-btn" onClick={scout.run} disabled={!path || !!scout.disabled} title={scout.disabled || scout.title}>
              {scout.label}
            </button>
          )}
          <button
            className={compare ? "v-btn on" : "v-btn"}
            onClick={() => onCompareModeChange?.(!compare)}
            title={compare ? "Back to a single view" : "Compare two volumes side by side"}
          >
            Compare
          </button>
          <button className="v-btn" onClick={() => setFull((f) => !f)} title={full ? "Exit fullscreen (Esc)" : "Enlarge"}>
            <ExpandIcon /> {full ? "Exit" : "Enlarge"}
          </button>
        </span>
      </div>
      <div className="vbar">
        <input
          value={field}
          onChange={(e) => setField(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && onPathChange(field)}
          placeholder="/path/to/volume.nii.gz or .mha"
        />
        <button onClick={() => onPathChange(field)}>Load</button>
      </div>
      {compare && (
        <div className="vbar">
          <input
            value={field2}
            onChange={(e) => setField2(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && onComparePathChange?.(field2)}
            placeholder="compare volume: or click one in the tree"
          />
          <button onClick={() => onComparePathChange?.(field2)}>Load</button>
          {dims2 && <span className="v-dims">{dims2}</span>}
        </div>
      )}
      <div className={compare ? "v-split" : "v-single"}>
        <div {...paneProps("a")}>
          <Canvas
            path={path}
            onDims={setDims}
            onReady={(nv) => {
              nvA.current = nv;
              couple();
            }}
            onLoaded={applyFocus}
          />
          {compare && compareTarget === "a" && targetBadge}
        </div>
        {compare && (
          <div {...paneProps("b")}>
            {comparePath ? (
              <Canvas
                path={comparePath}
                onDims={setDims2}
                onReady={(nv) => {
                  nvB.current = nv;
                  couple();
                }}
              />
            ) : (
              <div className="canvas-wrap v-empty">
                {compareTarget === "b"
                  ? "Click a volume in the tree to compare"
                  : "Click here, then a volume in the tree"}
              </div>
            )}
            {compareTarget === "b" && targetBadge}
          </div>
        )}
      </div>
    </section>
  );
}
