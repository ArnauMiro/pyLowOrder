#!/usr/bin/env python
#
# Example of KAN with xfoil dataset.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import torch
import pyLOM, pyLOM.NN

device = pyLOM.NN.select_device("cpu") # Force CPU for this example, if left in blank it will automatically select the device


## Load datasets and set up the results output
DATAFILE = os.path.join('DATA','AIRFOIL.h5') # set the path to AIRFOIL.h5
OUTDIR   = os.path.join('out','KAN_xfoil_dataset')
pyLOM.NN.create_results_folder(OUTDIR)

d = pyLOM.Dataset.load(DATAFILE)

input_scaler  = pyLOM.NN.MinMaxScaler()
output_scaler = pyLOM.NN.MinMaxScaler()

dataset = pyLOM.NN.Dataset(
    variables_out=(d['cp'],),
    variables_in=d.xyz,
    parameters=[d.get_variable('Re'), d.get_variable('AoA')],
    inputs_scaler=input_scaler,
    outputs_scaler=output_scaler,
    snapshots_by_column=True
)
td_train, td_test = dataset.get_splits_by_parameters([0.8, 0.2])

sample_input, sample_output = td_train[0]

model = pyLOM.NN.KAN(
    input_size=sample_input.shape[0],
    output_size=sample_output.shape[0],
    hidden_size=31,
    n_layers=3,
    p_dropouts=0.0,
    layer_type=pyLOM.NN.ChebyshevLayer,
    model_name="kan_example_xfoil",
    device=device,
    degree=7
)

training_params = {
    "epochs": 20,
    "lr": 1e-5,
    'batch_size': 8,
    "print_eval_rate": 1,
    "optimizer_class": torch.optim.Adam,
    "scheduler_class": torch.optim.lr_scheduler.StepLR,
    "scheduler_kwargs":{
        "gamma": 0.95,
        "step_size": 3 * len(td_train) // 8 # in batches: each 3 epochs
    },
    "scheduler_step_on_epoch": False,
    "max_norm_grad": 10,
    "save_logs_path":OUTDIR,
}

pipeline = pyLOM.NN.Pipeline(
    train_dataset=td_train,
    test_dataset=td_test,
    model=model,
    training_params=training_params,
)

training_logs = pipeline.run()


## check saving and loading the model
pipeline.model.save(os.path.join(OUTDIR,"model.pth"))
model = pyLOM.NN.KAN.load(os.path.join(OUTDIR, "model.pth"))
preds = model.predict(td_test, batch_size=250)

scaled_preds = output_scaler.inverse_transform([preds])[0]
scaled_y     = output_scaler.inverse_transform([td_test[:][1]])[0]


evaluator = pyLOM.NN.RegressionEvaluator()
evaluator(scaled_y, scaled_preds)
evaluator.print_metrics()

pyLOM.NN.plot_true_vs_pred(scaled_y, scaled_preds, os.path.join(OUTDIR, 'true_vs_pred.png'))
pyLOM.NN.plot_train_test_loss({'KAN': {'train': training_logs['train_loss']}}, save_path=os.path.join(OUTDIR, 'train_test_loss.png'), show=False)

pyLOM.cr_info()
pyLOM.show_plots()
