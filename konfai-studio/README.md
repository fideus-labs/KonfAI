# KonfAI Studio

![KonfAI Studio: the conversation on the left, a training run on the right with its progress bar, losses and curves.](docs/screenshot.png)

KonfAI Studio is a **chatbot** specialized for medical imaging that drives `konfai-mcp` end to
end. Point it at your own dataset and, from the conversation alone, you onboard the data, write
or reuse a model, train, predict, view the results, compare runs, keep and reproduce
experiments, then deploy the frozen model privately (on-prem or 100% in the browser).

KonfAI jobs run on the machine hosting Studio. Chat messages and tool results are sent to the
language-model endpoint you select, so use a local endpoint when those exchanges must stay
local. App and model downloads may still need network access. See the
[Studio guide](https://konfai.readthedocs.io/en/latest/usage/studio.html) for setup and data handling.

Studio adds no engine of its own: every capability maps onto an existing `konfai-mcp` tool.

## See it work

Five real sessions on real data. Each video is one continuous take, sped up but never cut.

### Train from your dataset

Point Studio at your images and ask in plain words. Studio inspects the dataset, writes and
validates the config, and asks before spending GPU time. Training runs with live curves and
validation samples, then the held-out cases are predicted, evaluated, and opened in the viewer
next to the ground truth.

https://github.com/user-attachments/assets/541ba05d-a4c0-4b20-b51a-1fa134293858

### Iterate and steer, live

Launch one more run and steer it while it trains. Change the learning rate or the validation
interval mid-run: the panel says when the trainer applied it, and the curves mark it. End the run
after the current epoch or stop the job when you decide, evaluate the same held-out cases, and
compare every run on a leaderboard that flags optimistic numbers.

https://github.com/user-attachments/assets/af68ab7d-c26f-45b5-9fca-1938058a129c

### Use a published model

Pick an app from the zoo and run its published weights on your own cases. GPU inference takes
seconds per case, the result is scored against your reference mask, and the segmentation opens
over its CT in the viewer.

https://github.com/user-attachments/assets/91310a7f-973e-4098-a23d-ef6cab072c00

### Fit a challenge task

How KonfAI is used in challenge season. Studio designs a loss shaped for the task's score,
writes it as a real PyTorch module, smoke tests it before any GPU hour, and plugs it into the
config by classpath. It trains under a time budget, scores the result the way the challenge
does, and claims nothing without a fair baseline.

https://github.com/user-attachments/assets/1c5e299e-8321-43f5-bc0e-fc5d0700bfcd

### Prepare a whole dataset

The TRANSFORM workflow processes 75 volumes under a 512 MiB memory cap. The plan states, case
by case, what will stream in slabs and what fits in memory. The whole dataset goes
through in about a minute and comes back verified.

https://github.com/user-attachments/assets/b9b4c01f-7bf0-4f61-86f6-5ae8ce784534

## Run

```bash
pip install konfai-studio
konfai-studio                           # -> http://127.0.0.1:8730
```

The published wheel already ships the built front. The default backend uses your
**Claude Code subscription** (no API key); `konfai-studio[openai]` and
`konfai-studio[anthropic]` add the alternatives. For a local model:
`KONFAI_STUDIO_LLM=openai KONFAI_STUDIO_LLM_BASE_URL=http://localhost:11434/v1 KONFAI_STUDIO_MODEL=qwen2.5:14b konfai-studio`.

The same choice is in the interface: pick the backend beside the composer and **Connect…** takes its
server URL and key, stored `0600` under the workspaces root. The environment wins on start-up.

## Scout: visual inspection of a result

The *Scout* tab of the right panel lists the experiment's [KonfAI Scout](https://github.com/fideus-labs/KonfAI/tree/main/konfai-scout)
inspections. It appears with the experiment's first report. In each one, a vision model looked at a segmentation,
a registration or a synthesis slice by slice,
zoomed on what looked off, measured regions with KonfAI Eval and wrote down localised defects with their evidence.
Each observation shows its kind (measured, suspected, confirmed), severity, confidence, the measurements it cites
and its evidence images. *Go to* loads the case's image in the viewer and puts the crosshair on the observation.

The assistant launches an inspection through konfai-mcp's `run_scout_inspection`, and you follow it like any other
job. It needs `pip install konfai-scout` beside konfai-mcp. Images reach a cloud model only when
`allow_cloud_images` is passed (a local OpenAI-compatible server needs no flag).

## Develop from a checkout

The front is git-ignored, so a checkout has to build it. Install `konfai-mcp` first:
otherwise pip fetches a release from PyPI in place of the checkout's own.

```bash
pip install -e ./konfai-mcp             # must precede studio, see above
pip install -e ./konfai-studio                 # installs the server dependencies
npm --prefix konfai-studio/frontend install    # once
npm --prefix konfai-studio/frontend run build  # builds the front into konfai_studio/web/
```

For hot reload of the front during development, run `npm --prefix konfai-studio/frontend run dev` (it proxies to
the Python server).

## Layout

- `konfai_studio/`: the Python package (the server behind the front, or BFF)
  - `server.py`: FastAPI that streams the chat over SSE, serves the front, streams volumes to NiiVue
  - Model backends: Claude Code (default), the Claude API or an OpenAI-compatible endpoint
  - `web/`: the built front (`index.html` + `assets/`, git-ignored; logos are committed)
- `frontend/`: the React + Vite source (chat panel + NiiVue viewer; `npm run build` emits into `web/`)
- `docs/`: the spec and the remote-deployment guide

See [`docs/STUDIO_SPEC.md`](docs/STUDIO_SPEC.md) for the design, and
[`docs/REMOTE.md`](docs/REMOTE.md) to serve it beyond loopback.
