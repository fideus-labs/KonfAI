# Copyright (c) 2026 Fideus Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""measure.py RESULT.json -- COMMAND...: run COMMAND in its own session and report its peak memory.

VRAM: nvidia-smi's per-process used_memory, summed over the session's processes, polled every 0.25 s; the other
processes' VRAM is kept too, to tell a real out-of-memory from the 10 GB cap. RAM: wait4's ru_maxrss (the largest
process, exact), the polled sums of the session's RSS, of its anonymous part and of its file-backed part (a mapped
input), and the cgroup's memory.peak when run in its own scope. COMMAND waits for the processes it starts, as
konfai-apps does: one it leaves running past its own exit is neither measured nor stopped."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

out, command = Path(sys.argv[1]), sys.argv[sys.argv.index("--") + 1 :]


def gpu() -> list[tuple[int, int]] | None:
    """(pid, MiB) of every process on the GPU, or None when nvidia-smi cannot say."""
    try:
        text = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
        return [(int(p), int(m)) for p, m in (line.split(",") for line in text.splitlines() if "," in line)]
    except (OSError, subprocess.SubprocessError, ValueError):  # no nvidia-smi, stalled, or a value given as [N/A]
        return None


def session(sid: int) -> list[int]:
    pids = []
    for entry in os.scandir("/proc"):
        if entry.name.isdigit():
            try:
                if os.getsid(int(entry.name)) == sid:
                    pids.append(int(entry.name))
            except OSError:
                pass
    return pids


def rss(pid: int) -> tuple[int, int, int]:
    """The process's resident bytes: all of them, the anonymous ones, and the file-backed ones (a mapped file)."""
    try:
        status = dict(
            line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines() if ":" in line
        )
        kib = [int(status.get(key, "0 kB").split()[0]) << 10 for key in ("VmRSS", "RssAnon", "RssFile")]
        return kib[0], kib[1], kib[2]
    except (OSError, ValueError):
        return 0, 0, 0


peak = {
    "vram_mib": 0,
    "others_vram_mib": 0,
    "gpu_unread": 0,
    "rss_sum": 0,
    "anon_sum": 0,
    "file_sum": 0,
    "processes": 0,
}
done = threading.Event()
timeline = []  # (seconds, VRAM MiB, RSS bytes, anonymous RSS bytes), one per poll


vram = [0]  # the last VRAM sample, for the timeline


def poll_gpu() -> None:
    """Its own loop: a slow nvidia-smi delays no RAM sample."""
    while not done.is_set():
        pids, used = set(session(child.pid)), gpu()
        if used is None:  # the VRAM is reported as unknown
            peak["gpu_unread"] += 1
            used = []
        vram[0] = sum(m for p, m in used if p in pids)
        peak["vram_mib"] = max(peak["vram_mib"], vram[0])
        peak["others_vram_mib"] = max(peak["others_vram_mib"], sum(m for p, m in used if p not in pids))
        done.wait(0.25)


def poll_ram() -> None:
    while not done.is_set():
        pids = session(child.pid)
        sizes = [rss(p) for p in pids]
        for i, key in enumerate(("rss_sum", "anon_sum", "file_sum")):
            peak[key] = max(peak[key], sum(s[i] for s in sizes))
        peak["processes"] = max(peak["processes"], len(pids))
        timeline.append((round(time.time() - start, 2), vram[0], sum(s[0] for s in sizes), sum(s[1] for s in sizes)))
        done.wait(0.25)


threads = [threading.Thread(target=f, daemon=True) for f in (poll_gpu, poll_ram)]
signal.signal(signal.SIGTERM, signal.default_int_handler)  # a kill stops the command as Ctrl+C does
start = time.time()
child = subprocess.Popen(command, start_new_session=True)
try:  # from the launch on, a Ctrl+C or a kill stops the command too
    for thread in threads:
        thread.start()
    _, status, usage = os.wait4(child.pid, 0)
    seconds = round(time.time() - start, 1)  # the command's, not the samplers' shutdown
except KeyboardInterrupt:  # stop the command too: it runs in its own session
    os.killpg(child.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        child.wait(10)
    with contextlib.suppress(ProcessLookupError):  # any member of the group still running
        os.killpg(child.pid, signal.SIGKILL)
    raise
done.set()
for thread in threads:
    thread.join()
unified = [line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::")]
peak_file = Path("/sys/fs/cgroup" + unified[0]) / "memory.peak" if unified else None  # cgroup v2 only
memory_peak = int(peak_file.read_text()) if peak_file is not None and peak_file.exists() else None
result = {
    "exit": os.waitstatus_to_exitcode(status),
    "seconds": seconds,
    "vram_gib": None if peak["gpu_unread"] else round(peak["vram_mib"] / 1024, 2),
    "others_vram_gib": None if peak["gpu_unread"] else round(peak["others_vram_mib"] / 1024, 2),
    "maxrss_gib": round(usage.ru_maxrss / 2**20, 2),
    "rss_sum_gib": round(peak["rss_sum"] / 2**30, 2),
    "anon_sum_gib": round(peak["anon_sum"] / 2**30, 2),
    "file_sum_gib": round(peak["file_sum"] / 2**30, 2),
    "cgroup_peak_gib": None if memory_peak is None else round(memory_peak / 2**30, 2),
    "cgroup": unified[0] if unified else None,  # its peak is this run's only in a scope of its own
    "processes": peak["processes"],
    "command": command,
}
out.write_text(json.dumps(result, indent=1))
out.with_suffix(".timeline").write_text("".join(f"{s} {v} {r >> 20} {a >> 20}\n" for s, v, r, a in timeline))
print(json.dumps({k: v for k, v in result.items() if k != "command"}))
sys.exit(0 if result["exit"] == 0 else 1)
