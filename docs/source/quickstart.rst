Quickstart
==========

Train, predict and evaluate a small segmentation model on one CPU, in about a minute. The four CT volumes are
synthetic and written by a script: there is nothing to download.

Get the example
---------------

:doc:`Install KonfAI <getting-started/installation>` first. The examples are not in the package: take them from the
repository, at your version.

.. code-block:: bash

   git clone --branch "v$(konfai --version)" https://github.com/fideus-labs/KonfAI.git
   cp -r KonfAI/examples/Segmentation/TwoClasses konfai-first-run
   cd konfai-first-run

Run the next commands from this folder.

Write the images
----------------

.. code-block:: bash

   python quickstart.py prepare

This writes one folder per case, with the image and its mask (0 = background, 1 = foreground):

.. code-block:: text

   Dataset/
   ├── CASE_000/
   │   ├── CT.mha
   │   └── SEG.mha
   ├── CASE_001/
   ├── CASE_002/
   └── CASE_003/      kept out of the training, to check the model

Train, predict and evaluate
---------------------------

Each command reads one YAML file of the folder.

.. code-block:: bash

   export OMP_NUM_THREADS=1
   konfai TRAIN -y --cpu 1 --config Config.yml
   konfai PREDICTION -y --cpu 1 --config Prediction.yml --models "$(python quickstart.py checkpoint)"
   konfai EVALUATION -y --cpu 1 --config Evaluation.yml
   python quickstart.py verify

On PowerShell, write ``$env:OMP_NUM_THREADS = "1"`` instead of the ``export`` line.

``quickstart.py checkpoint`` prints the path of the trained model. ``quickstart.py verify`` checks that the four masks
are written on the grid of their image, and computes their scores again. It ends with ``"verified_cases": 4``.

See the result
--------------

* **The masks**: ``Predictions/CT_TWO_CLASSES/Dataset/<case>/PRED.mha``. Open one over its ``CT.mha`` in 3D Slicer.
* **The scores**: ``Evaluations/CT_TWO_CLASSES/Metric_TRAIN.json``. The Dice is about 0.98 on the four cases,
  ``CASE_003`` included. The shapes are simple, so this says that the workflow runs, not how good the model is.
* **The model**: ``Checkpoints/CT_TWO_CLASSES/``. The file named after a date is the best model.
  ``resume_latest.pt`` continues a training that stopped.

``CT_TWO_CLASSES`` is the ``train_name`` written in the three files. A run also writes the defaults it used into these
files. :ref:`what-a-run-writes` lists every file.

Next
----

* :doc:`getting-started/your-data`: the same three files on your images.
* :doc:`config_guide/index`: what is in these files.
* :doc:`usage/apps`: run a published model instead of training one.
