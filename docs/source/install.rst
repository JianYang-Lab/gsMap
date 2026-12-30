.. _installation:

Installation
============

If you're new to gsMap, start with **CPU**. You can run the tutorials without a GPU.

Install from PyPI
-----------------

**1. Create an environment.** If you already have ``uv``, start at ``uv venv``.

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh
   export PATH="$HOME/.local/bin:$PATH"
   uv venv --python 3.13
   source .venv/bin/activate

**2. Choose your hardware** and run the command in that tab.

.. tab:: CPU

   .. code-block:: bash

      uv pip install "gsMap[cpu]==2.0.0b4" --torch-backend=cpu

.. tab:: CUDA 12.6

   .. code-block:: bash

      uv pip install "gsMap[cuda126]==2.0.0b4" --torch-backend=cu126

.. tab:: CUDA 12.8

   .. code-block:: bash

      uv pip install "gsMap[cuda128]==2.0.0b4" --torch-backend=cu128

.. tab:: CUDA 13.0

   .. code-block:: bash

      uv pip install "gsMap[cuda130]==2.0.0b4" --torch-backend=cu130

.. tab:: TPU

   .. code-block:: bash

      uv pip install "gsMap[tpu]==2.0.0b4" --torch-backend=cpu

   JAX runs on the TPU and PyTorch runs on the CPU.

**3. Check the installation.**

.. code-block:: bash

   gsmap --version

You should see ``2.0.0b4``. You're ready to :doc:`download the tutorial data <downloads>`.

Create an environment with Conda
--------------------------------

If you prefer Conda, replace step 1 with the following commands, then follow
steps 2 and 3 above.

.. code-block:: bash

   conda create --name gsmap python=3.13 pip
   conda activate gsmap
   python -m pip install uv

Install from source
-------------------

To use the latest code on a CPU:

.. code-block:: bash

   git clone https://github.com/JianYang-Lab/gsMap.git
   cd gsMap
   uv sync --locked --python 3.13 --extra cpu
   source .venv/bin/activate
   gsmap --version

For a GPU or TPU, replace ``cpu`` with ``cuda126``, ``cuda128``, ``cuda130`` or ``tpu``.
Choose only one compute backend.

Upgrading from gsMap 1.x
------------------------

gsMap 1.x users should read :doc:`upgrading` for the renamed commands and new reference
resources. To keep using gsMap 1.x, install ``"gsMap<2"``; its source is on the
`1.x branch <https://github.com/JianYang-Lab/gsMap/tree/1.x>`_.

Check GPU or TPU access
-----------------------

Run accelerator checks inside a session that has access to the selected device:

.. code-block:: bash

   python -c "import torch; print(torch.__version__, torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
   python -c "import jax; print(jax.__version__, jax.devices())"

For a CUDA installation, also run a small operation in each framework:

.. code-block:: bash

   python -c "import torch; print(torch.ones(1, device='cuda'))"
   python -c "import jax.numpy as jnp; print(jnp.ones(1).block_until_ready())"

Troubleshooting
---------------

CUDA kernel compatibility errors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If PyTorch reports ``no kernel image is available for execution on the device``, the
installed wheel does not include kernels for the available GPU architecture. Select a
compatible backend using the `PyTorch CUDA support matrix
<https://github.com/pytorch/pytorch/blob/main/RELEASE.md#pytorch-cuda-support-matrix>`_.
For example, to use CUDA 12.6 from a source checkout:

.. code-block:: bash

   uv sync --extra cuda126

Timeout while downloading a large PyTorch wheel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

CUDA-enabled PyTorch wheels are large. On a slow connection, increase uv's HTTP timeout:

.. code-block:: bash

   UV_HTTP_TIMEOUT=600 uv sync --extra cuda126

JAX cannot initialize CUDA
~~~~~~~~~~~~~~~~~~~~~~~~~~

Confirm that the installed NVIDIA driver supports the selected CUDA backend using the
`JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_. Also
check that ``LD_LIBRARY_PATH`` is not overriding the CUDA and cuDNN libraries
installed by the wheels.
