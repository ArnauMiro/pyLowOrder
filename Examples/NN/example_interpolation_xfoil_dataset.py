#!/usr/bin/env python
#
# Example comparing the classical interpolators (linear, k-NN, RBF, POD+RBF and Isomap+RBF) with an MLP.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import time, numpy as np, torch, matplotlib.pyplot as plt
import pyLOM, pyLOM.NN
from torch.utils.data import Subset

device = pyLOM.NN.select_device("cpu") # Force CPU for this example, if left in blank it will automatically select the device


def cp_plot(x, y_true, y_preds, params, cases, path):
    r"""
    Auxiliary function to plot the pressure coefficient of some test cases.

    Args:
        x (np.ndarray): Chordwise coordinate of the points, shape ``(n_points,)``.
        y_true (np.ndarray): True Cp of the test cases, shape ``(n_test_cases, n_points)``.
        y_preds (dict): Predicted Cp of the test cases by each model, by name.
        params (np.ndarray): Re and AoA of the test cases, shape ``(n_test_cases, 2)``.
        cases (list): Test cases to plot.
        path (str): Path of the figure.
    """
    plt.figure(figsize=(6 * len(cases), 5))
    for j, case in enumerate(cases):
        plt.subplot(1, len(cases), j + 1)
        plt.plot(x, y_true[case], "ko", ms=3, label="True")
        for name, y_pred in y_preds.items():
            plt.plot(x, y_pred[case], ".-", lw=1, ms=2, label=name)
        plt.gca().invert_yaxis()
        plt.xlabel("x/c")
        plt.ylabel("Cp")
        plt.title(f"Re = {params[case, 0]:.0f}, AoA = {params[case, 1]:.1f}")
        plt.grid(True)
        plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)


## Load datasets and set up the results output
DATAFILE = os.path.join('DATA','AIRFOIL.h5') # set the path to AIRFOIL.h5
OUTDIR   = os.path.join('out','interpolation_xfoil_dataset')
pyLOM.NN.create_results_folder(OUTDIR)

d        = pyLOM.Dataset.load(DATAFILE)
n_points = d.xyz.shape[0]
params   = np.c_[d.get_variable('Re'), d.get_variable('AoA')]


## Interpolation by cases: one row per case, the inputs are the flight conditions and the outputs the whole Cp distribution.
## The Cp distribution of a new flight condition is interpolated from those of the neighbouring training cases.
case_output_scaler = pyLOM.NN.MinMaxScaler()
cases = pyLOM.NN.Dataset(
    variables_out=(d['cp'],),
    mesh_shape=(n_points,),
    variables_in=params,
    inputs_scaler=pyLOM.NN.MinMaxScaler(),
    outputs_scaler=case_output_scaler,
    snapshots_by_column=True
)
generator = torch.Generator().manual_seed(42)
cases_train, cases_test = cases.get_splits([0.8, 0.2], generator=generator)


## Interpolation by points and MLP: one row per mesh point, the inputs are the coordinates and the flight conditions, and the output Cp.
## The interpolators use all the training rows: the linear one triangulates them in the 4D space of the inputs, which takes much longer,
## and the RBF one uses only the nearest rows of each input (a global RBF would solve a dense system with one unknown per row). These neighbours must
## span all the inputs for the polynomial of the kernel: with too few of them they all share the same Re, so 200 neighbours are used.
## POD+RBF and Isomap+RBF reduce the whole field of each case, so they only work with one row per case.
## The splits contain all the points of the same cases as the splits above.
point_output_scaler = pyLOM.NN.MinMaxScaler()
points = pyLOM.NN.Dataset(
    variables_out=(d['cp'],),
    variables_in=d.xyz,
    parameters=[d.get_variable('Re'), d.get_variable('AoA')],
    inputs_scaler=pyLOM.NN.MinMaxScaler(),
    outputs_scaler=point_output_scaler,
    snapshots_by_column=True
)

def rows_of(case_indices):
    r"""
    Rows of the dataset by points that belong to some cases.

    Args:
        case_indices (list): Indices of the cases.

    Returns:
        list: Indices of the rows, ``n_points`` for each case.
    """
    return (torch.as_tensor(case_indices)[:, None] * n_points + torch.arange(n_points)).reshape(-1).tolist()

points_train, points_test = Subset(points, rows_of(cases_train.indices)), Subset(points, rows_of(cases_test.indices))


## Classical interpolators: no iterative training, the fit only prepares the interpolation from the training samples
models = {
    "Linear (cases)":     (pyLOM.NN.LinearInterpolator(), {}, cases_train, cases_test, case_output_scaler),
    "k-NN (cases)":       (pyLOM.NN.KNNInterpolator(k=4, power=2.0), {}, cases_train, cases_test, case_output_scaler),
    "RBF (cases)":        (pyLOM.NN.RBFInterpolator(kernel="thin_plate_spline"), {}, cases_train, cases_test, case_output_scaler),
    "POD+RBF (cases)":    (pyLOM.NN.PODRBFInterpolator(n_modes=0.9999), {}, cases_train, cases_test, case_output_scaler),
    "Isomap+RBF (cases)": (pyLOM.NN.IsomapRBFInterpolator(n_neighbors=8), {}, cases_train, cases_test, case_output_scaler),
    "Linear (points)":    (pyLOM.NN.LinearInterpolator(), {}, points_train, points_test, point_output_scaler),
    "k-NN (points)":      (pyLOM.NN.KNNInterpolator(k=4, power=2.0), {}, points_train, points_test, point_output_scaler),
    "RBF (points)":       (pyLOM.NN.RBFInterpolator(kernel="cubic", neighbors=200), {}, points_train, points_test, point_output_scaler),
}


## MLP, with the same set up as in example_MLP_xfoil_dataset.py (its learning rate decay given as a StepLR scheduler)
sample_input, sample_output = points_train[0]
mlp = pyLOM.NN.MLP(
    input_size=sample_input.shape[0],
    output_size=sample_output.shape[0],
    hidden_size=128,
    n_layers=3,
    p_dropouts=0.1,
    device=device,
)
mlp_params = {
    "epochs": 250,
    "lr": 0.00015,
    "scheduler_class": torch.optim.lr_scheduler.StepLR,
    "scheduler_kwargs": {"step_size": 15, "gamma": 0.98},
    "batch_size": 512,
    "loss_fn": torch.nn.MSELoss(),
    "optimizer_class": torch.optim.Adam,
    "print_rate_epoch": 50,
}
models["MLP"] = (mlp, mlp_params, points_train, points_test, point_output_scaler)


## Train all the models and predict the Cp distribution of the test cases, shape (n_test_cases, n_points)
y_true = d['cp'][:, cases_test.indices].T
y_preds, fit_times = {}, {}
for name, (model, training_params, train, test, output_scaler) in models.items():
    pyLOM.pprint(0, f"\n---- {name} ----")
    pipeline = pyLOM.NN.Pipeline(
        train_dataset=train,
        test_dataset=test,
        model=model,
        training_params=training_params,
    )
    start = time.perf_counter()
    pipeline.run()
    fit_times[name] = time.perf_counter() - start

    y_pred = output_scaler.inverse_transform([model.predict(test)])[0]
    y_preds[name] = np.asarray(y_pred).reshape(-1, n_points)


## Comparison, with the metrics over all the points of the test cases
evaluator = pyLOM.NN.RegressionEvaluator()
pyLOM.pprint(0, f"\n{'Model':<19} {'Fit time (s)':>13} {'MSE':>11} {'MAE':>11} {'R2':>8} {'AE 99%':>8}")
for name, y_pred in y_preds.items():
    m = evaluator(y_true.reshape(-1, 1), y_pred.reshape(-1, 1))
    pyLOM.pprint(0, f"{name:<19} {fit_times[name]:>13.3f} {m['mse']:>11.4e} {m['mae']:>11.4e} {m['r2']:>8.4f} {m['ae_99']:>8.4f}")

# Plot the interpolators by cases and the MLP
plotted = {name: y_pred for name, y_pred in y_preds.items() if "(points)" not in name}
cp_plot(d.xyz[:, 0], y_true, plotted, params[cases_test.indices], cases=[0, 1, 2], path=os.path.join(OUTDIR, 'cp_test_cases.png'))

pyLOM.cr_info()
pyLOM.show_plots()
