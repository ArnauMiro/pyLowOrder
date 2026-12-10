#!/usr/bin/env python
#
# PYLOM Testsuite
# Run ClusteredPipeline (classifier plus one MLP per cluster) on the airfoil dataset
#
# Last revision: 03/12/2026
import sys, json, numpy as np, torch
import pyLOM, pyLOM.NN

DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
PARAMS    = json.loads(str(sys.argv[4]).replace("'",'"').lower())
NCLUSTERS = int(PARAMS['n_clusters'])
SEED      = 42
GEN       = torch.Generator().manual_seed(SEED)


## Set device
device = pyLOM.NN.select_device('cpu')


## Data loading
d = pyLOM.Dataset.load(DATAFILE)
y = d.X(*VARIABLES)[:,0]

## Build synthetic cluster labels from the continuous field (quantile split)
labels = np.digitize(y, np.quantile(y, np.linspace(0, 1, NCLUSTERS+1)[1:-1])).astype(np.float64)


## Generate torch dataset, outputs are the field and the cluster label
dataset = pyLOM.NN.Dataset(
    variables_out       = (y, labels),
    variables_in        = d.xyz,
    parameters          = [d.get_variable('Re')[:1], d.get_variable('AoA')[:1]],
    inputs_scaler       = None,
    outputs_scaler      = None,
    snapshots_by_column = True
)

dataset.remove_column(3, from_variables_out=False)
dataset.remove_column(2, from_variables_out=False)


## Scale inputs and outputs, the pipeline unscales the cluster column
input_scaler  = pyLOM.NN.MinMaxScaler()
output_scaler = pyLOM.NN.MinMaxScaler()

def scale(inputs, outputs, input_scaler, output_scaler):
    return input_scaler.fit_transform(inputs), output_scaler.fit_transform(outputs)

dataset.map(
    scale,
    fn_kwargs={"input_scaler": input_scaler, "output_scaler": output_scaler},
    batched=True,
    batch_size=len(dataset),
)

td_train, td_valid, td_test = dataset.get_splits([0.6, 0.2, 0.2], return_views=False, generator=GEN)


## Generate models: a classifier for the cluster and one MLP per cluster
if NCLUSTERS == 2:
    classifier = pyLOM.NN.BinaryClassifier(2, n_estimators=30, max_depth=3, seed=SEED, verbose=False)
else:
    classifier = pyLOM.NN.MulticlassClassifier(2, NCLUSTERS, n_estimators=30, max_depth=3, seed=SEED, verbose=False)

models_dict          = {"classifier": classifier}
training_params_dict = {"classifier": {}}
for cid in range(NCLUSTERS):
    models_dict[f"regressor_{cid}"]          = pyLOM.NN.MLP(2, 1, n_layers=2, hidden_size=16, seed=SEED, verbose=False)
    training_params_dict[f"regressor_{cid}"] = {"epochs": 20, "batch_size": 16, "lr": 1e-2, "print_rate_epoch": 0}

pipeline = pyLOM.NN.ClusteredPipeline(
    td_train,
    cluster_col_idx      = 1,
    valid_dataset        = td_valid,
    test_dataset         = td_test,
    models_dict          = models_dict,
    training_params_dict = training_params_dict,
    scalers              = [input_scaler, output_scaler],
)
pipeline.run()


## Evaluate the full clustered model on the test set
evaluators_dict = {"classifier": None, "full_model": [pyLOM.NN.RegressionEvaluator()]}
for cid in range(NCLUSTERS):
    evaluators_dict[f"regressor_{cid}"] = None

metrics = pipeline.evaluate(evaluators_dict, scalers=[input_scaler, output_scaler], set_to_use="test", verbose=False)
_, y_true, y_pred = metrics["full_model"][1]
y_true = y_true.numpy() if torch.is_tensor(y_true) else np.asarray(y_true)

## Clusters predicted by the classifier on the test set
probs     = pipeline.models["classifier"].predict(td_test)
predicted = (probs[:,0] >= 0.5).astype(np.int64) if probs.shape[1] == 1 else np.argmax(probs, axis=1)
counts    = np.bincount(predicted, minlength=NCLUSTERS)


## Testsuite output
pyLOM.pprint(0,'TSUITE y_test       =',y_true.min(),y_true.max(),y_true.mean())
pyLOM.pprint(0,'TSUITE y_pred       =',y_pred.min(),y_pred.max(),y_pred.mean())
pyLOM.pprint(0,'TSUITE clusters     =',counts.min(),counts.max(),counts.mean())
pyLOM.pprint(0,'TSUITE mse          =',metrics["full_model"][0]["mse"])

pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
