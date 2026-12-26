// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import { Terminal } from "@xterm/xterm";
import { FitAddon } from "@xterm/addon-fit";
import "@xterm/xterm/css/xterm.css";
import { ChevronIcon } from "./icons";

// The bottom drawer is a real login shell rooted at the workspace: run nvidia-smi, activate an env,
// inspect files. The job log lives in the Live tab now, so this is a general-purpose terminal.
export default function Console({ initialOpen = false }: { initialOpen?: boolean }) {
  const [open, setOpen] = useState(initialOpen);
  const [connected, setConnected] = useState(false);
  const hostRef = useRef<HTMLDivElement>(null);
  const termRef = useRef<Terminal | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  // Spin up the shell the first time the drawer opens (lazy), then keep it alive across collapses: // the host is only hidden, so the session and scrollback survive.
  useEffect(() => {
    if (!open || !hostRef.current || (wsRef.current && wsRef.current.readyState <= WebSocket.OPEN)) return;
    termRef.current?.dispose(); // the one of a shell that ended
    const term = new Terminal({
      fontFamily: "ui-monospace, 'JetBrains Mono', Menlo, Consolas, monospace",
      fontSize: 12.5,
      cursorBlink: true,
      theme: { background: "#05070c", foreground: "#c8d0de", cursor: "#8fe0c6", selectionBackground: "#22304a" },
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(hostRef.current);
    fit.fit();
    termRef.current = term;
    fitRef.current = fit;

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/api/terminal`);
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;
    ws.onopen = () => {
      setConnected(true);
      ws.send(JSON.stringify({ type: "resize", cols: term.cols, rows: term.rows }));
    };
    ws.onmessage = (e) => term.write(typeof e.data === "string" ? e.data : new Uint8Array(e.data));
    ws.onclose = () => {
      setConnected(false);
      term.write("\r\n\x1b[2m[shell ended: reopen the drawer to start a new one]\x1b[0m\r\n");
    };
    term.onData((d) => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "input", data: d })));
    term.onResize(({ cols, rows }) => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "resize", cols, rows })));
  }, [open]);

  // Teardown only when the whole app unmounts.
  useEffect(
    () => () => {
      if (wsRef.current) wsRef.current.onclose = null;
      wsRef.current?.close();
      termRef.current?.dispose();
      wsRef.current = null;
      termRef.current = null;
      fitRef.current = null;
    },
    [],
  );

  // Fit to the drawer whenever it opens or the window resizes.
  useEffect(() => {
    if (!open) return;
    const refit = () => {
      fitRef.current?.fit();
      termRef.current?.focus();
    };
    const id = window.setTimeout(refit, 60);
    window.addEventListener("resize", refit);
    return () => {
      window.clearTimeout(id);
      window.removeEventListener("resize", refit);
    };
  }, [open]);

  return (
    <section className={open ? "console open" : "console"}>
      <div className="console-head" onClick={() => setOpen((o) => !o)}>
        <button className="ctab on" aria-expanded={open}>
          Terminal
        </button>
        {open && <span className={connected ? "cst running" : "cst"}>{connected ? "connected" : "…"}</span>}
        <span className="cbar-spacer" />
        <button className="toggle" aria-label={open ? "Collapse terminal" : "Open terminal"} aria-expanded={open}>
          <ChevronIcon open={open} />
        </button>
      </div>
      <div className="term-host" ref={hostRef} style={{ display: open ? "block" : "none" }} />
    </section>
  );
}
