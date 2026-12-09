# Use KonfAI Studio

KonfAI Studio is a chat interface for inspecting datasets, running KonfAI workflows
and viewing their outputs. It uses the same tools as the {doc}`MCP server <mcp>`.
You supply the language model or connect an account you already use.

## Install and open Studio

```bash
python -m pip install konfai-studio
konfai-studio
```

Open `http://127.0.0.1:8730`. The package includes the web interface.

The assistant needs a language model. With the Claude CLI installed and logged in, Studio
uses it and there is nothing to set. For the Claude API or a local model, see
[Connect a language model](#connect-a-language-model).

## Know what is sent to the model

KonfAI jobs run on the machine hosting Studio. Your chat messages and tool results
are sent to the selected language-model endpoint; those results can include dataset
paths, metadata and measurements. A hosted model therefore receives part of the
conversation and workflow context.

Use a local model endpoint when those exchanges must stay on your machine. Model,
app and dependency downloads can still contact external services; a local LLM alone
does not make every workflow offline.

## A first session

The pictures below come from demo data. Your session shows your own data.

### 1. Choose a way in

```{figure} ../_static/konfai-studio-start.png
:alt: Studio's start page with three choices: use a published model, refine one on your data, train your own.
:width: 100%

The start page. Each choice starts from what you have.
```

| You have | Choose | What happens |
| --- | --- | --- |
| Images to process | **Use a published model** | The app catalogue opens. Pick an app, then name your images. |
| A few annotated cases | **Refine one on your data** | Studio reads your folder and proposes the published model to fine-tune, or the registration preset to tune. |
| A dataset | **Train your own** | Studio reads your folder and proposes a model, its losses and a validation split. |

You can also describe the task in your own words. Under the three choices,
**Inspect a result**, **Prepare a dataset** and **Score predictions** start the shorter jobs.

### 2. Point to your data

Choose the folder in the picker, or paste its path in the message. Studio reads the
dataset on the machine that hosts it: the cases, the image groups, their size and
spacing, the labels. It reports what it found, and what looks ambiguous, before it
proposes anything.

### 3. Agree on the plan

The assistant proposes a configuration and runs nothing until you agree. Ask for
changes in plain words: "smaller patches", "hold out five cases", "train on the CPU".
Once you agree, it writes the configuration, checks it, and launches the run.

### 4. Follow the run

```{figure} ../_static/konfai-studio.png
:alt: Studio with the conversation on the left and a training run on the right: progress bar, losses and curves.
:width: 100%

A training run. The right panel follows what the assistant does.
```

The run opens in its own tab: the progress bar first, then the current losses and
metrics, the training and validation curves, and the log below. While it trains you
can change the learning rate or the validation interval, ask for a validation pass
now, or stop it. The run's record keeps each change: its iteration, who sent it (you
from the panel, or the assistant) and when.

### 5. Look at the result

Ask for a prediction on the held-out cases. The written volumes appear in the
**Workspace** tree. Click one to open it in the viewer, and turn on **Compare** to
place it beside its image or its reference. A label map is drawn with one colour per
label.

```{figure} ../_static/konfai-studio-viewer.png
:alt: Studio with the conversation, the experiment's files, and a CT beside its label map in the viewer.
:width: 100%

The experiment's files, and a CT compared with its label map.
```

### 6. Score, inspect, compare

| Ask | You get |
| --- | --- |
| "Evaluate the predictions against the labels." | One score per case and their summary, kept with the run. |
| "Inspect this result with Scout." | A report of located defects in the **Scout** tab. Images reach a hosted model only if you allow it. |
| "Train a second run with a lower learning rate." | A second tab, and a **Leaderboard** tab that ranks the runs. |
| "What changed between these two runs?" | The difference between their configurations, next to their scores. |

You can also start from what is on screen. A right-click on a case of the scores, on
a file of the tree or on a run's tab lists what can be done with it, and the **⋯** at
the end of a row opens the same menu. *Inspect with Scout* is offered on a case and on
a volume, and the viewer has a **Scout** button for what it shows. These requests go to
the assistant as a message, so they stay in the conversation. The cases of a run are
listed worst first. When the assistant names a volume by its path, click the path to
open it in the viewer.

### 7. Keep the model

Every run keeps its resolved configuration, its checkpoints and its scores in the
experiment's workspace, with the exact command, the environment and the package
versions it was launched with. The experiment's menu renames, exports or bundles it,
and a colleague can import the export and run it again. Ask
the assistant to package the trained model as an app to run it on another machine.

## More things to ask

| Goal | Example |
| --- | --- |
| Run a published model | "Segment the CT volumes in /data/ct with TotalSegmentator." |
| Register a pair | "Register this MR to this CT with IMPACT-Reg and show me the result." |
| Refine a published model | "Fine-tune that app on my 12 annotated cases, and score it before and after." |
| Prepare a dataset | "Resample /data/raw to 1 mm spacing and clip the intensities to [-1000, 1000]." |
| Score existing predictions | "Compare the masks in /out with the labels in /ref." |
| Check a result | "Inspect /out/P003/seg.nii.gz against /data/P003/ct.nii.gz." |

## Model, effort and device

The settings under the message box choose the model that runs the assistant, how
hard it works on a turn (more effort checks more and takes longer), and the device
the jobs run on: automatic, CPU, or one or several GPUs.

The microphone button dictates a message. It needs a browser with speech recognition:
Chrome or Edge. Firefox does not offer it. It listens in your browser's language at
first: choose another under **Dictation** in the assistant settings, beside the model.

## Connect a language model

| Backend | What you need | Configuration |
| --- | --- | --- |
| Claude Code, the default | Claude CLI installed and logged in | No API key needed |
| Claude API | The `anthropic` extra and your API credentials | `KONFAI_STUDIO_LLM=anthropic` |
| Local or other OpenAI-compatible endpoint | The `openai` extra and a running model server | `KONFAI_STUDIO_LLM=openai` |

For the Claude API, install the extra, then set your key in the environment or in
Studio's LLM panel:

```bash
python -m pip install "konfai-studio[anthropic]"
```

For an existing local model server, install the other extra:

```bash
python -m pip install "konfai-studio[openai]"
```

In the LLM panel, select the compatible backend, enter its API base URL (for example
`http://localhost:11434/v1` for a local Ollama server) and the name of a model that
server has installed. For setup through the environment, select the backend with
`KONFAI_STUDIO_LLM=anthropic` or `KONFAI_STUDIO_LLM=openai` and set
`KONFAI_STUDIO_MODEL`. The Claude API uses `ANTHROPIC_API_KEY`. An OpenAI-compatible
endpoint uses `KONFAI_STUDIO_LLM_BASE_URL` and, when required,
`KONFAI_STUDIO_LLM_API_KEY`.

Settings entered in the panel are saved in `.konfai_studio/credentials.json` under
the workspace root (`~/KonfAI_Workspaces` by default). Environment variables take
precedence. On Linux and macOS the file is restricted to its owner; on Windows it
inherits the workspace's permissions.

## Access Studio from another machine

Studio binds to loopback by default. A non-loopback address requires
`KONFAI_STUDIO_TOKEN`; use a TLS reverse proxy for network access. See the
[single-operator deployment guide](https://github.com/fideus-labs/KonfAI/blob/main/konfai-studio/docs/REMOTE.md)
for authentication, proxy configuration and service setup.
