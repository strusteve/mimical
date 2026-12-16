Installation
============

Mimical can be installed with pip:

.. code-block:: bash

    pip install mimical

To install from source:

.. code-block:: bash

    git clone https://github.com/strusteve/mimical
    cd mimical
    pip install -e .

Dependencies (installed automatically): numpy, torch, astropy, rich, scipy,
matplotlib, nautilus-sampler, pandas, corner, shapely and pyro-ppl.
Catalogue fitting in parallel additionally needs ``mpi4py``, and cleaning
images with ``se_clean=True`` needs SourceExtractor available as ``sex``.

.. note::

   Output is written to ``mimical_output/`` in the working directory at the
   time ``mimical`` is imported.
