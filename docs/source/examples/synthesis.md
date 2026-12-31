```{include} ../../../examples/Synthesis/README.md
```

## Next

- {doc}`../usage/apps`: `VBoussot/ImpactSynth`, a published model that does this task.
- {doc}`../usage/custom-models`: write the local classes this example uses.
- {doc}`../config_guide/training`: every key of `Config.yml`. The GAN cuts the images twice: `Trainer.Dataset.Patch` gives the
  3D patch, and `ModelPatch` of the generator the 2D slices.
