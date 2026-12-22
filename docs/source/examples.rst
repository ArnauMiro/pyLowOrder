Examples
========

This is the examples section, here you can find some notebooks that will guide you through the basic usage of pyLOM. The data used for these notebooks can be found in the following Hugging face repository: https://huggingface.co/datasets/bef-18/pyLOM_examples/tree/main

API examples
------------

Short examples of the main classes and functions of pyLOM, for users and developers writing their own scripts.

.. toctree::
   :maxdepth: 2
   :glob:

   notebook_examples/example_API_mesh_dataset.ipynb
   notebook_examples/example_API_pyQvarsi.ipynb
   notebook_examples/example_API_matrix_operations.ipynb
   notebook_examples/example_API_decompositions.ipynb
   notebook_examples/example_API_statistics_signals.ipynb
   notebook_examples/example_API_parallel.ipynb

ROM examples
------------

The reduced order models on the flow past a cylinder, and how to use weights and several datasets with them.

.. toctree::
   :maxdepth: 2
   :glob:

   notebook_examples/example_POD_cylinder.ipynb
   notebook_examples/example_DMD_cylinder.ipynb
   notebook_examples/example_SPOD_cylinder.ipynb
   notebook_examples/example_PCA_cylinder.ipynb
   notebook_examples/example_GPOD_cylinder.ipynb
   notebook_examples/example_MANIFOLD_cylinder.ipynb
   notebook_examples/example_weights_cylinder.ipynb
   notebook_examples/example_multi_cylinder.ipynb

NN examples
-----------

Neural network models.

.. toctree::
   :maxdepth: 2
   :glob:

   notebook_examples/NN/example_NN_basic_tools
   notebook_examples/NN/example_NN_regression_models
   notebook_examples/NN/example_NN_optuna
   notebook_examples/NN/example_NN_interpolators
   notebook_examples/NN/example_NN_classifiers
   notebook_examples/NN/example_NN_autoencoders
   notebook_examples/NN/example_NN_GNS
   notebook_examples/NN/example_NN_PINN
   notebook_examples/NN/example_NN_diffusion
   notebook_examples/NN/example_NN_SHRED
   notebook_examples/NN/example_NN_GAVI
   notebook_examples/NN/example_NN_GAVI_SHRED

RL examples
-----------

Reinforcement learning.

.. toctree::
   :maxdepth: 2
   :glob:

   notebook_examples/RL/example_RL_airfoils
   notebook_examples/RL/example_RL_wings
