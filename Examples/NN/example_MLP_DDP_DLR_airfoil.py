#!/usr/bin/env python
#
# Example of MLP trained on several GPUs with DistributedDataParallel (MLP.fit with ddp=True).
#
# Launch it as any parallel pyLOM script, with one MPI process per GPU, e.g. on 4 GPUs:
#   srun -n 4 python example_MLP_DDP_DLR_airfoil.py      (Slurm, in a job with 4 GPUs)
#   mpirun -np 4 python example_MLP_DDP_DLR_airfoil.py   (a workstation with 4 GPUs)
# Every process runs the whole script with the whole datasets; in each epoch, each one trains on a different part of
# the training set and the gradients are averaged over all of them. With a single process it is a serial training.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import time, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyLOM, pyLOM.NN
from pyLOM.utils import MPI_RANK, MPI_SIZE, mpi_barrier, mpi_gather

seed = 19

def load_dataset(fname,inputs_scaler,outputs_scaler):
    '''
    Auxiliary function to load a dataset into a pyLOM NN dataset. Each process reads a part of the points of the
    file and the points of all the processes are gathered, since with ddp every process needs the whole dataset
    '''
    d = pyLOM.Dataset.load(fname)
    return pyLOM.NN.Dataset(
        variables_out=(mpi_gather(d["CP"],all=True),),
        variables_in=mpi_gather(d.xyz,all=True),
        parameters=[d.get_variable("AoA"), d.get_variable("Mach")],
        inputs_scaler=inputs_scaler,
        outputs_scaler=outputs_scaler,
    )

def true_vs_pred_plot(y_true, y_pred, path):
    """
    Auxiliary function to plot the true vs predicted values
    """
    num_plots = y_true.shape[1]
    plt.figure(figsize=(10, 5 * num_plots))
    for j in range(num_plots):
        plt.subplot(num_plots, 1, j + 1)
        plt.scatter(y_true[:, j], y_pred[:, j], s=1, c="b", alpha=0.5)
        plt.xlabel("True values")
        plt.ylabel("Predicted values")
        plt.title(f"Scatterplot for Component {j+1}")
        plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)

def plot_train_test_loss(train_loss, test_loss, path):
    """
    Auxiliary function to plot the training and test loss of each epoch
    """
    plt.figure()
    epochs = np.arange(1, len(train_loss) + 1)
    plt.plot(epochs, train_loss, label="Training Loss")
    plt.plot(epochs, test_loss, label="Test Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.legend()
    plt.grid()
    plt.savefig(path, dpi=300)


## Load datasets and set up the results output
DATADIR = 'DATA' # set the path to the folder with NLR7301_TRAIN.h5 and NLR7301_TEST.h5
OUTDIR  = os.path.join('out','MLP_DDP_DLR_airfoil')
pyLOM.NN.create_results_folder(OUTDIR)

# Each process fits its own scalers with the whole datasets, so all of them get the same ones
input_scaler  = pyLOM.NN.MinMaxScaler()
output_scaler = pyLOM.NN.MinMaxScaler()
td_train = load_dataset(os.path.join(DATADIR,'NLR7301_TRAIN.h5'),input_scaler,output_scaler)
td_test  = load_dataset(os.path.join(DATADIR,'NLR7301_TEST.h5'),input_scaler,output_scaler)
pyLOM.pprint(0, f'{MPI_SIZE} processes; train {len(td_train)} samples, test {len(td_test)} samples', flush=True)

# The same seed in all the processes: the same initial weights (DDP also copies those of rank 0 to the others)
model = pyLOM.NN.MLP(
    input_size=4, # x, y, AoA, Mach
    output_size=1, # CP
    hidden_size=129,
    n_layers=6,
    p_dropouts=0.15,
    seed=seed,
    verbose=False,
)

# batch_size is the batch of each process: each optimizer step uses batch_size * MPI_SIZE samples (the effective
# batch) and an epoch has MPI_SIZE times fewer steps, so the same accuracy may need more epochs. Larger effective
# batches usually need a larger learning rate, here scaled by sqrt(MPI_SIZE); to reproduce the serial training with
# batch B, use batch_size = B // MPI_SIZE instead
training_params = {
    "epochs": 50,
    "lr": 0.000838 * np.sqrt(MPI_SIZE),
    "batch_size": 119,
    "optimizer_class": torch.optim.Adam,
    "scheduler_class": torch.optim.lr_scheduler.StepLR,
    "scheduler_kwargs": {"step_size": 1, "gamma": 0.99},
    "loss_fn": torch.nn.MSELoss(),
    "print_rate_epoch": 5,
    "ddp": True,
}
start = time.perf_counter()
training_logs = model.fit(td_train, td_test, **training_params)
elapsed = time.perf_counter() - start
pyLOM.pprint(0, f'Training: {elapsed:.1f} s, {elapsed / training_params["epochs"]:.3f} s per epoch with {MPI_SIZE} processes', flush=True)

# Only rank 0 writes the file; the other processes wait for it before loading the model
model.save(os.path.join(OUTDIR,"model.pth"))
mpi_barrier()
model = pyLOM.NN.MLP.load(os.path.join(OUTDIR, "model.pth"), verbose=False)

# Every process holds the whole model: the predictions are the same in all of them, and rank 0 reports them
preds = model.predict(td_test, batch_size=2048)
scaled_preds = output_scaler.inverse_transform(preds)
scaled_y     = output_scaler.inverse_transform(td_test[:][1])
if MPI_RANK == 0:
    evaluator = pyLOM.NN.RegressionEvaluator()
    evaluator(scaled_y, scaled_preds)
    evaluator.print_metrics()
    true_vs_pred_plot(scaled_y, scaled_preds, os.path.join(OUTDIR, 'true_vs_pred.png'))
    plot_train_test_loss(training_logs['train_loss'], training_logs['test_loss'], os.path.join(OUTDIR, 'train_test_loss.png'))

pyLOM.cr_info()
