#!/usr/bin/env python
#
# PYLOM Testsuite
# Run the classical interpolators on the airfoil dataset
#
# Last revision: 12/12/2026
import sys, os, json, numpy as np, torch, optuna
import pyLOM, pyLOM.NN

DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
PARAMS    = json.loads(str(sys.argv[4]).replace("'",'"'))
MODEL     = PARAMS['model']             # Interpolator class in pyLOM.NN
ROWS      = PARAMS.get('rows', 'cases') # 'cases': one row per case, 'points': one row per mesh point
KWARGS    = PARAMS.get('kwargs', {})    # Arguments of the interpolator
SEARCH    = PARAMS.get('search', {})    # Optuna search space, [low, high] ranges or lists of choices (none: no optimization)
STRIDE    = PARAMS.get('cases_stride', 1) # Use one case out of every STRIDE, to keep the slow cases short
SEED      = 42
GEN       = torch.Generator().manual_seed(SEED)


## Data loading
d = pyLOM.Dataset.load(DATAFILE)
y = d.X(*VARIABLES)[:, ::STRIDE]


## Load pyLOM dataset and set up results output
RESUDIR = os.path.join(OUTDIR,f'{MODEL}_{ROWS}_{DATAFILE}')
pyLOM.NN.create_results_folder(RESUDIR,verbose=False)


## Generate torch dataset and split it by cases (flight conditions)
input_scaler  = pyLOM.NN.MinMaxScaler()
output_scaler = pyLOM.NN.MinMaxScaler()
parameters    = [d.get_variable('Re')[::STRIDE], d.get_variable('AoA')[::STRIDE]]
sizes         = [0.6, 0.2, 0.2] if SEARCH else [0.8, 0.2]

if ROWS == 'cases':
    # Inputs are the parameters and outputs the whole field
    dataset = pyLOM.NN.Dataset(
        variables_out       = (y,),
        mesh_shape          = (d.xyz.shape[0],),
        variables_in        = np.column_stack(parameters),
        inputs_scaler       = input_scaler,
        outputs_scaler      = output_scaler,
        snapshots_by_column = True
    )
    splits = dataset.get_splits(sizes, generator=GEN)
else:
    # 'points': inputs are the coordinates and the parameters, and outputs the field at that point
    dataset = pyLOM.NN.Dataset(
        variables_out       = (y,),
        variables_in        = d.xyz,
        parameters          = parameters,
        inputs_scaler       = input_scaler,
        outputs_scaler      = output_scaler,
        snapshots_by_column = True
    )
    splits = dataset.get_splits_by_parameters(sizes, generator=GEN)

td_train, td_test = splits[0], splits[-1]


## Generate model, with its hyperparameters optimized by Optuna if there is a search space
model_class = getattr(pyLOM.NN, MODEL)

if SEARCH:
    optimizer = pyLOM.NN.OptunaOptimizer(
        optimization_params = {**KWARGS, **{key: tuple(space) for key, space in SEARCH.items()}},
        n_trials            = 10,
        direction           = "minimize",
        save_dir            = None,
        sampler             = optuna.samplers.TPESampler(seed=SEED)
    )
    pipeline = pyLOM.NN.Pipeline(
        train_dataset = td_train,
        valid_dataset = splits[1],
        test_dataset  = td_test,
        model_class   = model_class,
        optimizer     = optimizer,
    )
else:
    pipeline = pyLOM.NN.Pipeline(
        train_dataset   = td_train,
        test_dataset    = td_test,
        model           = model_class(**KWARGS),
        training_params = {},
    )

training_logs = pipeline.run()


## check saving and loading the model
pipeline.model.save(os.path.join(RESUDIR,"model.pth"), verbose=False)
model = model_class.load(os.path.join(RESUDIR,"model.pth"))
preds, trues = model.predict(td_test, return_targets=True)

scaled_preds = output_scaler.inverse_transform([preds])[0]
scaled_y     = output_scaler.inverse_transform([trues])[0]


## Testsuite output
pyLOM.pprint(0,'TSUITE y            =',y.min(),y.max(),y.mean())
pyLOM.pprint(0,'TSUITE scaled_y     =',scaled_y.min(),scaled_y.max(),scaled_y.mean())
pyLOM.pprint(0,'TSUITE scaled_preds =',scaled_preds.min(),scaled_preds.max(),scaled_preds.mean())

pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
