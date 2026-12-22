#!/usr/bin/env python
#
# Example of a diffusion model (flow matching with FluidFlow) on 2D fields of an analytic function of two parameters.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np, torch
import pyLOM, pyLOM.NN

from torch.utils.data           import TensorDataset
from generate_synthetic_2d_data import AnalyticalFunctionDataset


## Generate the data
data_resolution = (16, 16)
generator = AnalyticalFunctionDataset(nx=data_resolution[0], ny=data_resolution[1], x_range=(0, 2*np.pi), y_range=(0, 2*np.pi))

solutions_random, parameters_random = generator.generate_dataset(
    n_samples=1000,
    alpha1_range=(-2.0, 2.0),
    alpha2_range=(-2.0, 2.0)
)
pyLOM.pprint(0, f"Generated {len(solutions_random)} samples with random parameter sampling with shape {solutions_random.shape}.")
# add channel dimension to solutions
solutions_random = solutions_random[:, None, :, :]
n_train = int(0.8 * len(solutions_random))
# standardize the data
solutions_train = torch.from_numpy(solutions_random[:n_train]).float()
solutions_test = torch.from_numpy(solutions_random[n_train:]).float()
train_mean, train_std = solutions_train.mean(), solutions_train.std()
solutions_train = (solutions_train - train_mean) / train_std
solutions_test = (solutions_test - train_mean) / train_std
train_data = TensorDataset(solutions_train, torch.from_numpy(parameters_random[:n_train]).float())
test_data = TensorDataset(solutions_test, torch.from_numpy(parameters_random[n_train:]).float())


## Build the model
model = pyLOM.NN.DiT(
    depth=4,
    hidden_size=128,
    patch_size=1,
    num_heads=4,
    input_size=data_resolution, # dataset grid size
    cond_dim=2, # number of parameters (alpha1, alpha2)
    class_dropout_prob=0.2,
    in_channels=1,
    use_swiglu=True,
    # qk_norm=True, # when bf16 training
    attn_type="vanilla",  # window, linear, vanilla
    mlp_ratio=2.5,
)

OUTDIR = os.path.join('out','diffusion_synth')
pyLOM.NN.create_results_folder(OUTDIR)

diffusion = pyLOM.NN.Diffusion(
    model,
    input_size=data_resolution,
    cond_scale=2.0,
    sampling_method="euler",
    num_sampling_steps=400,
    results_folder=OUTDIR,
    use_cpu=True,
)


## Train the model
diffusion.fit(
    train_data,
    dataset_test=test_data, # small_val_dataset is to avoid timeout when training on 2 GPUs
    train_batch_size=64,
    train_lr=2e-4,
    train_num_steps=100,  # total training steps, only to show the workflow: it needs about 20000 to converge (use a GPU)
    gradient_accumulate_every=1,  # gradient accumulation steps
    ema_decay=0.995,  # exponential moving average decay
    # amp=True,     # turn on mixed precision
    # mixed_precision_type='bf16',
    save_and_sample_every=20000,
    eta_min_scheduler=1e-6,
    max_grad_norm=1.0,
    compile_model=True,
    split_batches=True
)


## Save and load the model, and draw a sample for each test case
diffusion.save(os.path.join(OUTDIR, "final_model.pt"))
diffusion = diffusion.load(os.path.join(OUTDIR, "final_model.pt"))
samples   = diffusion.predict(test_data, batch_size=16)

evaluator = pyLOM.NN.RegressionEvaluator()
evaluator(solutions_test.numpy().reshape(-1, 1), samples.reshape(-1, 1))
evaluator.print_metrics()

pyLOM.cr_info()
