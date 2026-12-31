# App sessions and journals

A session keeps an app loaded and answers one prediction after another. 3D Slicer's interactive mode runs one. This page
is for a program that talks to a session, and for replaying what one did.

## Start a session

```bash
konfai-apps infer APP --session -o OUT --gpu 0
```

The session reads events on its standard input, one JSON per line. It writes its answers on its standard output, each
after `konfai-session:`. The model is loaded once and an image is read once, so each prediction costs a prediction only.

It takes `infer`'s `--set`, `--tta`, `--ensemble`, `--prediction-file`, the patch options and one `--gpu` (the CPU without
it). With `--host`, the session runs on a [server](app-server-api.md), on its first GPU unless you name one. The server
runs the app as it is and refuses the other options.

## The events

```json
{"id": "<UUIDv7>", "type": "Image", "kind": "add", "path": "/images/a", "data": {"uri": "image.mha"}}
{"id": "<UUIDv7>", "type": "Object", "kind": "add", "path": "/images/a/objects/o",
 "data": {"inputs": [{"image": "a"}, {"points": [[12.5, -40.2, 88.0]], "kinds": ["positive"]}]}}
```

| You send | It means |
| --- | --- |
| `Image` (add, remove) | an image to work on |
| `Object` (add, update, remove) | something to predict on an image, with every input of the app in its order |
| `Session` | start again from nothing |
| `Resync` | what changed since the revision I hold (`since`) |
| `Revert` | put the outputs back as they were at a revision (`to`) |

The session writes a `Session` event when it starts. An `Object` added or updated is answered by a `Prediction`, whose
`cause` is the event's id. It gives the path of each output, in `OUT/<prediction id>/`, and its hash.

- Points are in millimetres, in LPS, in the order (x, y, z), as in a `.fcsv`. Each is `positive`, `negative` or `box` (two
  opposite corners). A `.fcsv` can be given instead.
- An event that is refused changes nothing. An event sent twice gets its first answer. A server
  keeps the files of the last prediction only, and answers an error for an earlier one.
- A run that fails ends the session: every event is refused until a `Session` comes.
- An app that needs another app keeps it loaded too, and computes its output once per image.

The full schema is `konfai_apps/session.schema.json`.

## The journal

Every event and every prediction is added to `OUT/konfai-session.jsonl`, in order. What KonfAI wrote of each run
(`Prediction.yml`, `Weights.json`, `Plan.json`) is kept in `OUT/records/`, and the files the client gave, such as a mask
edited by hand, in `OUT/inputs/`.

`konfai-apps infer` without `--session` writes the same journal beside its outputs.

## Replay a journal

```bash
konfai-apps replay OUT/konfai-session.jsonl
```

`replay` sends the same events to a new session and compares each prediction with the first one: identical, or else the
Dice of a mask or the largest difference of an image. `replay.json` holds the comparison, and says whether identical
results were to be expected (the same app, KonfAI, device, and a fixed seed).

With `--app` or `--set`, it replays the same clicks with another app or another setting, to compare the two. `-o` says
where the replay goes.
