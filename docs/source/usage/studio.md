# KonfAI Studio

KonfAI Studio is a chat in your browser. You say what you want in plain words, and it reads your images, runs KonfAI and
shows the results in a viewer.

## Open it

```bash
python -m pip install konfai-studio
konfai-studio
```

Then open `http://127.0.0.1:8730`.

The chat needs a language model. With the Claude CLI installed and logged in, there is nothing to set. For the Claude API or
a model on your own machine, see [below](#connect-a-language-model).

```{important}
Your images stay on the machine that runs Studio, unless you agree to send views of them to a hosted model for
{doc}`Scout <scout>`. Your messages and the results of the tools go to the language model:
folder names, sizes, scores. With a hosted model, they leave your machine.
```

## A first session

### 1. Say what you have

```{figure} ../_static/konfai-studio-start.png
:alt: Studio's start page with three choices: use a published model, refine one on your data, train your own.
:width: 100%

The start page. Each choice starts from what you have.
```

| You have | Choose |
| --- | --- |
| Images to process | **Use a published model**: pick an app, then name your images |
| A few annotated cases | **Refine one on your data**: Studio proposes a model to train further |
| A dataset | **Train your own**: Studio proposes a network, its losses and the cases to hold out |

You can also write it in your own words, such as "Segment the CT volumes in /data/ct with TotalSegmentator" or "Resample
/data/raw to 1 mm". Give the folder on the machine that runs Studio.

### 2. Agree on the plan

Studio reads the folder, says what it found and proposes a plan. Nothing runs until you agree. Ask for changes: "smaller
patches", "hold out five cases", "train on the CPU".

### 3. Follow the run

```{figure} ../_static/konfai-studio.png
:alt: Studio with the conversation on the left and a training run on the right: progress bar, losses and curves.
:width: 100%

A training run. The right panel follows what the assistant does.
```

The run has its own tab, with its progress, its curves and its log. You can change the learning rate, ask for a validation
or stop it while it trains.

### 4. Look at the result

```{figure} ../_static/konfai-studio-viewer.png
:alt: Studio with the conversation, the experiment's files, and a CT beside its label map in the viewer.
:width: 100%

The experiment's files, and a CT compared with its label map.
```

Click an image of the **Workspace** tree to open it. **Compare** puts it beside its image or its reference.

### 5. Score it, compare it, keep it

| Ask | You get |
| --- | --- |
| "Evaluate the predictions against the labels." | A score per case, the worst first, and a summary |
| "Inspect this result with Scout." | A list of the places where it looks wrong ({doc}`scout`) |
| "Train a second run with a lower learning rate." | A second run, and a **Leaderboard** that ranks the two |
| "What changed between these two runs?" | The difference between their configs, beside their scores |
| "Package this model as an app." | An app to run on another machine |

A right-click on a case, a file or a run lists what can be done with it. The menu of the experiment renames it, exports it
for a colleague or packages it. Each run keeps its config, its checkpoints, its scores and the versions it ran with.

The settings under the message box choose the language model, how long it works on an answer, and the device of the runs.
The microphone dictates a message, in Chrome and Edge.

## Connect a language model

| Language model | Install | Set |
| --- | --- | --- |
| Claude Code (default) | the Claude CLI, logged in | nothing |
| Claude API | `python -m pip install "konfai-studio[anthropic]"` | `KONFAI_STUDIO_LLM=anthropic`, `ANTHROPIC_API_KEY` |
| A server of yours (Ollama, vLLM…) or another OpenAI-compatible one | `python -m pip install "konfai-studio[openai]"` | `KONFAI_STUDIO_LLM=openai`, `KONFAI_STUDIO_LLM_BASE_URL`, `KONFAI_STUDIO_MODEL`, and `KONFAI_STUDIO_LLM_API_KEY` if it asks for one |

The LLM panel of Studio sets the same things. For a local Ollama, the address is `http://localhost:11434/v1`, and the model
one that it has installed.

What you enter in the panel is saved in `.konfai_studio/credentials.json`, in the workspace folder (`~/KonfAI_Workspaces`).
Environment variables come first. On Linux and macOS only you can read this file; on Windows it has the permissions of the
folder.

With a local model nothing of the conversation leaves your machine. Apps and their weights are still downloaded.

## Open it from another machine

Studio answers on its own machine only. To reach it over a network, it needs a token (`KONFAI_STUDIO_TOKEN`) and HTTPS: follow
the [deployment guide](https://github.com/fideus-labs/KonfAI/blob/main/konfai-studio/docs/REMOTE.md).
