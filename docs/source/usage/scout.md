# KonfAI Scout

A score says how good a result is. KonfAI Scout says where it is wrong and why. It reads one segmentation,
registration or synthesis result the way a person does at a viewer: it looks at slices, zooms on what looks
off, measures the suspect region, and writes a report of located defects.

## Install and inspect

```bash
python -m pip install "konfai-scout[claude-code]"

konfai-scout inspect --task segmentation --name case01 \
    --input image=ct.nii.gz --input prediction=seg.nii.gz --labels 1=kidney \
    --out reports/case01 --provider claude-code --allow-cloud-images
```

A few minutes later, `reports/case01/report.md` opens with the verdict and the findings:

```markdown
**Verdict: defective** (confidence 0.88, by model)

| Finding | Defect             | Kind      | Severity | Confidence  | Where                              |
|---------|--------------------|-----------|----------|-------------|------------------------------------|
| o001    | under_segmentation | suspected | major    | 0.90 (firm) | (98, 185, 771) mm, 75 x 70 x 48 mm |
| o002    | holes              | suspected | minor    | 0.60        | (-66, 188, 757) mm, 17 x 11 x 44 mm |
```

Each finding then has its own section, with the views that show it and the measurements it cites. The views
are saved beside the report, and `report.json` holds the same content for a program.

## Choose who reads

`--provider` names the model that looks at the images. Install the extra of the same name; `mock` needs none.

| `--provider` | Reads with | Images leave your machine |
| --- | --- | --- |
| `scout` | Scout's own model, served on your GPU (24 GB, Linux, `vllm` on the `PATH`) | No |
| `claude-code`, `codex` | Claude or ChatGPT under your login, no API key | Yes |
| `anthropic`, `openai` | The API with your key | Yes |
| `openai` with `--base-url` | A server of yours (vLLM, Ollama, LM Studio) | No, when the address is this machine |
| `mock` | A heuristic, to try the loop without a model | No |

Images of the case reach a hosted model only when you pass `--allow-cloud-images`. A `--base-url` on this
machine is local. At any other address the images go to that machine, and Scout asks for `--allow-cloud-images`
first. `--local-provider` lifts that check: it declares the server yours, and the images then leave this machine
without the flag. Pass it only for a server you control and trust. The model does not see the case's name, unless
you pass `--no-blind`.

## The three tasks

Each task takes its own inputs:

```bash
konfai-scout inspect --task registration --name pair07 \
    --input fixed=fixed.nii.gz --input moving=moving.nii.gz --input field=dvf.nii.gz \
    --out reports/pair07 --provider claude-code --allow-cloud-images

konfai-scout inspect --task synthesis --name ct01 \
    --input source=mr.nii.gz --input synthetic=sct.nii.gz \
    --out reports/ct01 --provider claude-code --allow-cloud-images
```

Without a reference, Scout judges the result against the image. Name each label with what it holds, as in
`--labels "1=liver without its vessels"`. With a reference (`--input truth=gt.nii.gz`, or `target=` for a
synthesis), Scout measures each region it flags against it, unless the config sets `measure: false`.

## Read the report

The report keeps three kinds of statement apart:

| Kind | Means |
| --- | --- |
| Measured property | A value Scout measured, with no judgement |
| Suspected error | Something seen in a view, not confirmed by a measurement |
| Confirmed error | An error that a measurement against a reference establishes |

Every location is a box in millimetres. The verdict is `defective` when a major or critical error is noted
with a confidence of 0.5 or more. A finding is a place to look at, not a diagnosis.

`--depth quick`, `standard` or `deep` sets how long Scout looks. `--max-usd` and `--max-seconds` stop an
inspection at a cost or a time, checked between the model's calls: past a limit Scout refuses further tools, but the call under way, a last
one that closes the report and, with `claude-code` or `codex`, a reminder can still run. The cost cap needs the model's price, and `codex` reports its cost only once
its loop has run: the report says when the cap could not stop it.

## From an app, a chat or Studio

- `konfai-apps inspect` inspects the result of an app, whose task and labels it knows. After `-i`, give what the app read,
  then what it wrote:

  ```bash
  konfai-apps inspect VBoussot/ImpactSynth:MR -i ./mr.mha -i ./prediction.mha --gt ./reference_ct.mha --gpu 0
  ```

  `konfai-apps pipeline --inspect PROVIDER` does it at the end of a run.
- An agent asks for one through the MCP server. See {doc}`mcp`.
- In {doc}`studio`, ask "Inspect this result with Scout": the report opens in the **Scout** tab. The same
  reports have a page of their own at `/?app=scout`, beside Studio at `http://127.0.0.1:8730`.

## Next steps

- [How it works](https://github.com/fideus-labs/KonfAI/blob/main/konfai-scout/docs/how-it-works.md):
  the views, the budget and the providers.
- [The report](https://github.com/fideus-labs/KonfAI/blob/main/konfai-scout/docs/report.md): every field,
  and how to share a report without the case's name or images.
