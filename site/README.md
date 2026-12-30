# The KonfAI site

Plain static pages presenting the KonfAI family: the engine, its apps, Scout, Studio, Edge and FidLab.
The documentation is on Read the Docs, and every "Docs" link here leads there. No framework and no external script: HTML pages, one stylesheet, the logos and one
screenshot under `assets/`, and `llms.txt` for agents. One part is built: the recorded demonstration of Studio (below). Every fact comes from the repository's own READMEs and docs,
except FidOpt's: its figures, the sentence the landing quotes and the dataset thumbnails come from
[fidopt.io](https://fidopt.io/), and the thumbnails load from there (they belong to their datasets, so they are not
copied here).

A page here presents one product: what it is, the product itself to try, and the doors to its guide. How to install,
configure or call it is written once, on Read the Docs.

## Serve it locally

```bash
python -m http.server 8000 --directory site
# then open http://127.0.0.1:8000/
```

## The recorded demonstration

`studio.html` shows Studio itself in a frame and `scout.html` Scout's own page (`demo.html?app=scout`): the real front,
answering from a recording instead of a running Studio. Nothing runs and nothing is written. The recording holds no
FidLab experiment.

- `demo-data/` is the recording: one file per answer and `index.json`, which maps each request to its file. The CT
  volumes are not recorded: they are read from the public demo dataset on Hugging Face.
- `demo/` is the built front. It is not in git: build it with `npm run build:demo` in `konfai-studio/frontend`
  (the site workflow does) to see the frames locally.
- To record again, start a Studio that holds only what may be published and run
  `konfai-studio/frontend/demo/record.mjs` (its header says how).

## The gallery of apps

No app is written in this site. `landing.js` asks the Hugging Face Hub for the public models tagged `konfai` and draws
each from its own files, by the rules of "How it appears" in the documentation (`usage/packaging-apps`). To change what a
card says or shows, change the repository.

`apps.html` is where a visitor chooses: a card per method, a dozen at first, a search and the three tasks. A repository is
one method and its app folders are that method's models, except FidOpt's (`GATHERED`): they gather methods of many
authors, so there each app is a card of its own, named by its `app.json`.

A click opens the app in a window over the gallery, a `<dialog>` of the same page: its images and Run on the left,
what they give on the right, its commands folded under them. `apps.html?app=owner/repository:app` opens it directly;
`#evaluation`, `#uncertainty` and `#training` name the task, and `apps.html#training` without an app is a training of
one's own. Back, Escape and the cross return to the gallery; the app keeps its image, and a run goes on. A task shows
when the repository has its files: `Evaluation*.yml`, `Uncertainty*.yml`, `Config.yml`. It runs in the page for the
apps of the gallery's own authors that hold the `manifest.json` written by `konfai-apps bundle --onnx`, for the
presets of `VBoussot/ImpactReg`, and for a fine-tuning when the app holds `model.train.onnx`; elsewhere its commands
take the place of the fields.

`OURS` in `landing.js` names the authors whose code this project vouches for: the others stand under "From other
authors". When the Hub does not answer, `apps.html` says so.

The plane of light over a picture is `design/scan.css`.

## KonfAI Edge

`edge.html` presents KonfAI Edge and gives the two lines that put an app in another page. In the window of an app, one
`<konfai-app>` serves the inference, the evaluation and the uncertainty: its `chain` names the task, its parts are
laid on the page's grid, and the image given stays from one task to the next. The preset chosen there goes into the
commands of the window and into its address (`&preset=`). The star of a card keeps the method among the visitor's
favorites, in this browser alone (`localStorage`, `konfai-favorites`): they come first in their section at the next visit, and a chip shows them alone.
An app of ours runs in the page when its folder holds the graph, and when each app it `needs` does too.
`<konfai-fine-tuning>` and `<konfai-workflow>` serve the trainings.

That training opens on the example of the dataset `VBoussot/konfai-demo` (`EXAMPLE` and `FOLDER` in `landing.js`): its
`Config.yml`, its network `UNet.yml` and five small scans. The checkpoint it leaves joins the files of the example's `App/`
folder, and the page runs that app on the scan the training held out. A visitor may also choose a folder of their own,
which is all that remains when the dataset does not answer.

Edge's package, NiiVue included, is the npm package `@fideus-labs/konfai-edge`, loaded from jsDelivr at the version `landing.js`
names (`EDGE`): the same address every site loads, nothing to fetch or serve here.

## Publishing

The site is hosted on GitHub Pages (`https://fideus-labs.github.io/KonfAI/`). The documentation is built from
`docs/source/` and hosted on Read the Docs.

`.github/workflows/site.yml` builds the demonstration, then deploys `site/` to GitHub Pages with `actions/upload-pages-artifact` and
`actions/deploy-pages`. Its only trigger is `workflow_dispatch`: nothing deploys until someone runs it by hand.
To switch it on:

1. In the repository settings, Pages, set the source to "GitHub Actions".
2. Run the "site" workflow from the Actions tab (or `gh workflow run site.yml`).

The pages use relative links only, so they also serve from any sub-path or from another static host.
`fidlab.html` says FidLab is under construction: its facts come from FidLab's own README.

The visual identity (fonts, tokens, components, the plane of light, the hero) is `design/` here; Studio imports the
fonts, the tokens and `scan.css` from it.
