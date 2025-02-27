Usage
=====

Command Line Interface
--------------------

Download Dataset
~~~~~~~~~~~~~~

.. code-block:: bash

   profuse download-dataset \
       --uniprot <UNIPROT_VERSION> \
       --go-evidence-codes <EVIDENCE_CODES>

Create Dataset
~~~~~~~~~~~~

.. code-block:: bash

   profuse create-dataset pdb_ch \
       --input <DOWNLOADED_DATA_PATH> \
       --output <OUTPUT_DATASET_PATH>

Create Split
~~~~~~~~~~

.. code-block:: bash

   profuse create-split <SPLIT_TYPE> \
       --dataset <OUTPUT_DATASET_PATH> \
       --output <SPLIT_OUTPUT_PATH>

Evaluate Predictions
~~~~~~~~~~~~~~~~~

.. code-block:: bash

   profuse evaluate benchmark <DATASET> <PREDICTIONS_DIR> [--output OUTPUT_PATH] 