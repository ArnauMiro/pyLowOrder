#!/usr/bin/env python
#
# PYLOM Testsuite
# Run the MLP with DistributedDataParallel (ddp=True) on the airfoil dataset
#
# Last revision: 17/12/2026
from __future__ import print_function, division

import sys, os, numpy as np, torch
import pyLOM, pyLOM.NN


DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
SEED      = 42
pyLOM.NN.set_seed(SEED) # same weights and splits in all the processes


## Set device
device = pyLOM.NN.select_device('cpu')


## Data loading
# The h5 file is read split among the processes; with ddp every process needs the whole dataset,
# and the training sampler gives each process its part of the samples
d   = pyLOM.Dataset.load(DATAFILE)
xyz = pyLOM.utils.mpi_gather(d.xyz,all=True)
y   = pyLOM.utils.mpi_gather(d.X(*VARIABLES),all=True)


## Load pyLOM dataset and set up results output
RESUDIR = os.path.join(OUTDIR,f'MLP_DDP_{DATAFILE}')
pyLOM.NN.create_results_folder(RESUDIR,verbose=False)


## Generate torch dataset
input_scaler  = pyLOM.NN.MinMaxScaler()
output_scaler = pyLOM.NN.MinMaxScaler()

dataset = pyLOM.NN.Dataset(
    variables_out       = (y,),
    variables_in        = xyz,
    parameters          = [d.get_variable('Re'), d.get_variable('AoA')],
    inputs_scaler       = input_scaler,
    outputs_scaler      = output_scaler,
    snapshots_by_column = True
)

td_train, td_test = dataset.get_splits([0.8, 0.2])


## Generate model
training_params = {
    "epochs": 5, # short training: the testsuite checks that it runs and is deterministic, not its accuracy
    "lr": 0.00015,
    "scheduler_class": torch.optim.lr_scheduler.StepLR,
    "scheduler_kwargs": {"step_size": 15, "gamma": 0.98},
    "batch_size": 256, # per process
    "loss_fn": torch.nn.MSELoss(),
    "optimizer_class": torch.optim.Adam,
    "print_rate_epoch": 10,
    "ddp": True,
}

sample_input, sample_output = td_train[0]
model = pyLOM.NN.MLP(
    input_size=sample_input.shape[0],
    output_size=sample_output.shape[0],
    hidden_size=32,
    n_layers=2,
    p_dropouts=0.1,
    device=device,
)

pipeline = pyLOM.NN.Pipeline(
    train_dataset=td_train,
    test_dataset=td_test,
    model=model,
    training_params=training_params,
)

training_logs = pipeline.run()


## DDP keeps the same weights in all the processes
weights = torch.cat([p.detach().flatten() for p in pipeline.model.parameters()]).cpu().numpy()
weights = pyLOM.utils.mpi_gather(weights[None,:],all=True)
weights_diff = np.abs(weights - weights[0]).max()
# The gradients are averaged over the processes, so the weights must be bitwise equal
if weights_diff > 0:
    pyLOM.utils.raiseError(f'The weights differ between processes (max difference <{weights_diff}>)')


## check saving (rank 0) and loading the model (all the processes)
pipeline.model.save(os.path.join(RESUDIR,"model.pth"))
pyLOM.utils.mpi_barrier()
model = pyLOM.NN.MLP.load(os.path.join(RESUDIR, "model.pth"))
preds = model.predict(td_test, batch_size=250)

scaled_preds = output_scaler.inverse_transform([preds])[0]
scaled_y     = output_scaler.inverse_transform([td_test[:][1].numpy()])[0]


## Testsuite output
pyLOM.pprint(0,'TSUITE y            =',y.min(),y.max(),y.mean())
pyLOM.pprint(0,'TSUITE scaled_y     =',scaled_y.min(),scaled_y.max(),scaled_y.mean())
pyLOM.pprint(0,'TSUITE scaled_preds =',scaled_preds.min(),scaled_preds.max(),scaled_preds.mean())
pyLOM.pprint(0,'TSUITE weights_diff =',weights_diff)

pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
