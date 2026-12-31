# The big picture

KonfAI trains, runs and scores deep-learning models for medical images. You describe an experiment in a YAML file
and run it with one command, without writing a training loop.

It does segmentation, synthesis and registration, on images of any size. A finished model is shared as an *app*, which
others run with one command.

## The parts

| Part | What it is for | Guide |
| --- | --- | --- |
| **KonfAI** | Train, predict, evaluate and prepare a dataset, from YAML files. | {doc}`quickstart` |
| **KonfAI Apps** | Run a published model on your images, or publish yours. | {doc}`usage/apps` |
| **IMPACT-Reg** | Align two images with a ready-made preset. | {doc}`usage/registration` |
| **KonfAI Edge** | Run the published apps in a browser tab, with nothing to install. | [Website](https://fideus-labs.github.io/KonfAI/edge.html) |
| **KonfAI Studio** | Do all this from a chat in your browser, with an image viewer. | {doc}`usage/studio` |
| **KonfAI Scout** | Look at one result and report where it is wrong. | {doc}`usage/scout` |
| **KonfAI MCP** | Let your own AI assistant run KonfAI. | {doc}`usage/mcp` |

Three sister projects go with it:

| Project | What it is for |
| --- | --- |
| [SlicerKonfAI](https://github.com/vboussot/SlicerKonfAI) | Run the apps inside 3D Slicer, on the images of a scene. |
| [FidOpt](https://fidopt.io/) | Compare published methods on public datasets, all scored the same way. |
| FidLab | Let an agent improve a method round after round. Not released yet. |

## Where to start

- You have images and want a result now: {doc}`usage/apps`.
- You want to see a training run, on a laptop: {doc}`quickstart`.
- You have images and masks and want your own model: {doc}`getting-started/your-data`.
- You already have a PyTorch or MONAI model: {doc}`usage/adopting-konfai`.

## From images to an app

```{raw} html
<figure class="kf-diagram">
  <ol class="kf-flow" style="--n: 6" aria-label="From images to an app">
    <li class="kf-step"><span>Data</span><b>Your images</b></li>
    <li class="kf-step"><span>Build</span><b>One YAML file</b></li>
    <li class="kf-step"><span>Run</span><b>Train, predict</b></li>
    <li class="kf-step kf-h-steel"><span>Score</span><b>Evaluate</b></li>
    <li class="kf-step kf-h-coral"><span>Inspect</span><b>Scout</b></li>
    <li class="kf-step kf-h-teal"><span>Ship</span><b>An app</b></li>
    <li class="kf-back kf-h-steel" style="grid-column: 2 / 6; --span: 4"><span><b>Improve</b>Not better yet? Change the file, score it again</span></li>
  </ol>
</figure>
```

### One file per workflow

Each command reads one YAML file: `konfai TRAIN` reads `Config.yml`, `konfai PREDICTION` reads `Prediction.yml`,
`konfai EVALUATION` reads `Evaluation.yml`. `konfai TRANSFORM` reads `Transform.yml` and prepares a dataset.
After a run the file also holds every default that was used, so it records what ran. {doc}`config_guide/index` explains
what is in it.

### Images larger than memory

KonfAI reads images where they are and can process them patch by patch, so an image does not have to fit in memory.
What fits is kept in memory, because it is faster. See {doc}`usage/large-images`.

## The project

KonfAI is open source under the [Apache-2.0 license](https://github.com/fideus-labs/KonfAI/blob/main/LICENSE) and
developed by Valentin Boussot and Fideus Labs [on GitHub](https://github.com/fideus-labs/KonfAI).
The [paper](https://www.arxiv.org/abs/2508.09823) presents it, {doc}`examples/visual-gallery` shows results, and
[FidOpt](https://fidopt.io/) publishes the scores of the apps.
