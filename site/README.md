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
each repository from its own files, by the rules of "How it appears" in the documentation (`usage/packaging-apps`).
`apps.html` and `edge.html` both show those tiles, most downloaded first, and the search of every page finds the same
apps. To change what a tile says or shows, change the repository. A click on a tile opens the window that asks where to
run the app; `apps.html?app=owner/repository:app` opens it directly.

`OURS` in `landing.js` names the authors whose code this project vouches for: the others stand under "From other
authors". When the Hub does not answer, `apps.html` says so and `edge.html` hides its form.

The plane of light over a picture is `design/scan.css`.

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

`edge.html` has the choice of the app, its images and its preset, and the evaluation and the uncertainty where the app
has them. Until KonfAI Edge is released, it writes the command of that run. `EDGE` in `landing.js` is the address of the
application: once set, the page loads `<konfai-app>` from it in place of the form. `?edge=http://127.0.0.1:<port>`
previews a local one.

The visual identity (fonts, tokens, components, the plane of light, the hero) is `design/` here; Studio keeps its own
copy of the fonts, the tokens and `scan.css` in `konfai-studio/frontend/src/design/`.
