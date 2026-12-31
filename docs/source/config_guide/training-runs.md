# Resume, change or repeat a training

## Resume

```bash
konfai RESUME -y --config Config.yml --model Checkpoints/MY_RUN/resume_latest.pt
```

`resume_latest.pt` is written at the end of each epoch, unless gradients are still being accumulated. The training
continues from there, with its optimizer, its schedulers and its early stopping. `epochs` counts from the very start: to train longer, raise it. After an early stop,
raise `patience` too.

`RESUME --lr` changes the learning rate. A checkpoint saved in the middle of an epoch is for predictions and cannot be
resumed. After an error the run leaves a `crash_<date>.pt`, which KonfAI never deletes.

## Follow the curves

Add `-tb` to `TRAIN`, with the `tensorboard` extra installed, and open the address it prints. TensorBoard has no password,
so it answers on this machine only. From another machine, forward the port:
`ssh -N -L <port>:127.0.0.1:<port> user@server`.

## Cross-validation

Write the held-out cases of each fold in a text file, one name per line, and train once per fold:

```yaml
Trainer:
  train_name: FOLD_0
  Dataset:
    validation: ./folds/fold_0.txt
```

`konfai PREDICTION --models` then takes the checkpoints of all the folds and averages them. Through the
{doc}`MCP server <../usage/mcp>`, `generate_folds` writes the files.

## Repeat a training

Without `manual_seed`, a training draws a seed and writes it in `Statistics/<train_name>/Seed.txt`. Set `manual_seed` to
that number to repeat the run.

The held-out cases are drawn at each launch: the same seed and the same cases give the same split, and `RESUME` takes the
seed of the run it continues. If you add, remove or rename cases, `RESUME`
warns and names those that changed side. To keep the same split, give `validation` a list or a file of case names.

A resumed run gives exactly the same numbers on the CPU with `num_workers: 0` and no augmentation. Otherwise it continues
at the next epoch and says that the result can differ.

## Change a training while it runs

The learning rate, the validation interval and the losses can change without a restart. The training goes on from the
same weights with the new setting.

- In {doc}`KonfAI Studio <../usage/studio>`, from the training's page.
- From an assistant, with the `control_training` tool of the {doc}`MCP server <../usage/mcp>`.
- From a script, by writing `Statistics/<train_name>/control.json`:

```json
{
  "revision": 1,
  "set_parameters": {
    "Trainer.Model.UNet.optimizer.lr": 0.0005,
    "Trainer.Model.UNet.outputs_criterions.UNetBlock_0:Head:Conv.targets_criterions.SEG.criterions_loader.CrossEntropyLoss.schedulers.Constant.value": 0.5,
    "Trainer.Model.UNet.outputs_criterions.UNetBlock_0:Head:Softmax.targets_criterions.SEG.criterions_loader.FocalLoss": {}
  }
}
```

Each entry is a path in the config and its new value. `null` removes the key, and a `.` inside a name is written `%2E`.
Raise `revision` at each request.

- The log says what changed, or why nothing did: a request that cannot be met changes nothing.
- The config in `Statistics/<train_name>/` follows the run and lists the changes under `Interventions`. A checkpoint keeps
  the same list, so `RESUME` finds them.
- Adding a loss, removing one or changing its arguments changes what the score measures. The best model so far is kept,
  and the search for the best starts again, as do early stopping and a plateau schedule. Changing a weight does not.
