#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# NN pipeline routines.
#
# Last rev: 02/10/2024

import numpy as np, copy, torch

from typing         import List, Dict, Any, Tuple
from .optimizer     import OptunaOptimizer
from .dataset       import Dataset
from ..utils.errors import raiseWarning, raiseError
from ..             import pprint

class Pipeline:
    r"""
    Pipeline class to train and evaluate models. 
    To optimize a model, provide an optimizer and model class.
    To train a model with fixed parameters, provide a model and training parameters.

    Args:
        train_dataset (Dataset): The training dataset.
        valid_dataset (Dataset, optional): The validation dataset (default: ``None``).
        test_dataset (Dataset, optional): The test dataset (default: ``None``).
        model (Model, optional): The model to train (default: ``None``).
            If optimizer and model_class are provided, this is not used.
        training_params (Dict, optional): The parameters for training the model (default: ``None``).
            If optimizer and model_class are provided, this is not used.
        optimizer (OptunaOptimizer, optional): The optimizer to use for optimization (default: ``None``).
        model_class (Model, optional): The model class to use for optimization (default: ``None``).
        evaluators (List, optional): The evaluators to use for evaluating the model (default: ``[]``).
    """

    def __init__(
        self,
        train_dataset,
        valid_dataset=None,
        test_dataset=None, 
        model=None, 
        training_params: Dict = None,
        optimizer: OptunaOptimizer = None,
        model_class=None,
        evaluators: List = [],
    ):
        self._model = model
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.valid_dataset = valid_dataset
        self.optimizer = optimizer
        self.training_params = training_params
        self.model_class = model_class
        self.evaluators = evaluators

        ok_opt_pipeline = (self.optimizer is not None) and (self.model_class is not None)
        ok_fixed_train = (self._model is not None) and (self.training_params is not None)
        if not (ok_opt_pipeline or ok_fixed_train):
            raiseError("Either model and training_params or optimizer and model_class must be provided")
        if ok_opt_pipeline and ok_fixed_train:
            raiseError("Provide either model and training_params or optimizer and model_class, not both")

    @property
    def model(self):
        """
        Get the trained model.
        """
        return self._model

    def run(self) -> Any:
        """
        Run the pipeline, this will train the model and return the output of the model's fit method. If optuna is used, the model will be trained with the optimized parameters.

        Returns:
            Any: The output of the model's fit method.
        """
        if self.optimizer is not None:
            if self.valid_dataset is None:
                self.valid_dataset = self.train_dataset
                raiseWarning( "Validation dataset not provided, using train dataset for evaluation on optimization")

            self._model, self.training_params = self.model_class.create_optimized_model(
                train_dataset = self.train_dataset,
                eval_dataset = self.valid_dataset,
                optuna_optimizer = self.optimizer,
            )
            pprint(0, "Training now a model with optimized parameters")

        model_output = self._model.fit(
            self.train_dataset, eval_dataset=self.valid_dataset, **self.training_params
        )

        return model_output
    
    def evaluate(
        self,
        evaluators,
        scalers: List = [None, None],
        set_to_use: str = "test",
        verbose: bool = True,
        evaluation_params: Dict | None = None,
    ) -> Tuple[Dict, List]:
        r"""
        Evaluate the model on the test dataset.

        Args:
            evaluators (List): The list of evaluators to use for evaluation.
            scalers (List, optional): The list of scalers to use for rescaling the inputs and outputs (default: ``[None, None]``).
            set_to_use (str, optional): The dataset to use for evaluation, must be one of "train", "valid" or "test" (default: ``"test"``).
            verbose (bool, optional): Whether to print the evaluation metrics (default: ``True``).
            evaluation_params (Dict, optional): The parameters to use for evaluation. If not provided, the training parameters will be used for evaluation (default: ``None``).

        Returns:
            Tuple[Dict, List]: A tuple containing the dictionary of metrics and the list of [x_true, y_true, y_pred].
            
        """
        if set_to_use == "train":
            if self.train_dataset is None:
                raiseError("Train dataset not provided, cannot evaluate model")
            self.evaluation_dataset = self.train_dataset
        elif set_to_use == "valid":
            if self.valid_dataset is None:
                raiseError("Validation dataset not provided, cannot evaluate model")
            self.evaluation_dataset = self.valid_dataset
        else:
            if self.test_dataset is None:
                raiseError("Test dataset not provided, cannot evaluate model")
            self.evaluation_dataset = self.test_dataset

        if evaluation_params is not None:
            self.evaluation_params = evaluation_params
        else:
            if self.training_params is not None:
                pprint(0, "Evaluation parameters not provided, using training parameters for evaluation")
                self.evaluation_params = self.training_params
            else:
                raiseError("Neither evaluation parameters nor training parameters are available, cannot evaluate model")
        
        if scalers is not None:
            if len(scalers) != 2:
                raiseError("scalers must be a list of two elements: [input_scaler, output_scaler]")
            input_scaler, output_scaler = scalers

        def _evaluate_model(model, training_params, dataset, evaluators, inputs_scaler, outputs_scaler, verbose=True, kwargs={}):
            y_pred = model.predict(dataset, **training_params)
            x_true, y_true = dataset[:]
            # A pyLOM dataset (possibly inside subsets) knows the layout of its outputs, such as a whole field
            # per row, which the scaler alone would read as one variable per column
            base = dataset
            while isinstance(base, torch.utils.data.Subset):
                base = base.dataset
            if inputs_scaler is not None:
                x_true = inputs_scaler.inverse_transform(x_true)
            if outputs_scaler is not None:
                if isinstance(base, Dataset):
                    y_true = base.inverse_scale_outputs(y_true, scaler=outputs_scaler)
                    y_pred = base.inverse_scale_outputs(y_pred, scaler=outputs_scaler)
                else:
                    y_true = outputs_scaler.inverse_transform(y_true)
                    y_pred = outputs_scaler.inverse_transform(y_pred)
            metrics = {}
            for evaluator in evaluators:
                metrics.update(evaluator(y_true, y_pred, **kwargs))
                if verbose:
                    evaluator.print_metrics()
            return metrics, [x_true, y_true, y_pred]
        
        if verbose:
            pprint(0, "\nEvaluation of the model:")
        metrics, predictions = _evaluate_model(
            self._model,
            self.evaluation_params,
            self.evaluation_dataset,
            evaluators,
            inputs_scaler = input_scaler,
            outputs_scaler = output_scaler,
            verbose = verbose,
        )

        return metrics, predictions


class ClusteredPipeline:
    r"""
    Train one surrogate model per cluster.
    
    Args:
        train_dataset (Dataset): The training dataset.
        cluster_col_idx (int): the index of the column containing the cluster labels.
        valid_dataset (Dataset, optional): The validation dataset (default: ``None``).
        test_dataset (Dataset, optional): The test dataset (default: ``None``).
        models_dict (Dict, optional): the dictionary of models to train for each cluster (default: ``None``).
        training_params_dict (Dict, optional): the dictionary of training parameters for each cluster (default: ``None``).
        optimizers_dict (Dict[OptunaOptimizer], optional): the dictionary of optimizers to use for each cluster (default: ``None``).
        model_classes_dict (Dict, optional): the dictionary of model classes to use for each cluster (default: ``None``).
        models_outputs_dict (Dict, optional): the dictionary to store the outputs of each model's fit method (default: ``None``).
        scalers (List, optional): Input and output scalers ``[input_scaler, output_scaler]`` fitted over the dataset, if it was scaled before being passed in. The output scaler is used to unscale the cluster column (default: ``None``).
    """
    def __init__(
        self,
        train_dataset,
        cluster_col_idx:        int,
        valid_dataset:          torch.utils.data.Dataset | None = None,
        test_dataset:           torch.utils.data.Dataset | None = None,
        models_dict:            Dict = None,
        training_params_dict:   Dict = None,
        optimizers_dict:        Dict = None,
        model_classes_dict:     Dict = None,
        models_outputs_dict:    Dict = None,
        scalers:                List = None,
    ):
        ok_opt_pipeline = (optimizers_dict is not None) and (model_classes_dict is not None)
        ok_fixed_train = (models_dict is not None) and (training_params_dict is not None)
        if not (ok_opt_pipeline or ok_fixed_train):
            raiseError(f"Either models_dict and training_params_dict or optimizers_dict and model_classes_dict must be provided.")
        if ok_opt_pipeline and ok_fixed_train:
            raiseError(f"Provide either models_dict and training_params_dict or optimizers_dict and model_classes_dict, not both.")

        self.cluster_col_idx = cluster_col_idx

        if scalers is not None:
            if len(scalers) != 2:
                raiseError("scalers must be a list of two elements: [input_scaler, output_scaler]")
            input_scaler, output_scaler = scalers
            if output_scaler is not None:
                col_scaler = copy.deepcopy(output_scaler)
                col_scaler.keep_columns([cluster_col_idx])
                train_dataset = self._unscale_cluster_column(train_dataset, col_scaler)
                valid_dataset = self._unscale_cluster_column(valid_dataset, col_scaler)
                test_dataset  = self._unscale_cluster_column(test_dataset, col_scaler)

        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.valid_dataset = valid_dataset

        self.n_clusters = self._get_n_clusters()

        self.dict_keys = ["classifier"]
        self.dict_keys += [f"regressor_{cid}" for cid in self._get_cluster_ids()]
        self.train_dataset_dict, self.valid_dataset_dict, self.test_dataset_dict = self._create_dataset_dict()

        if models_dict is not None:
            if not all(k in models_dict.keys() for k in self.dict_keys):
                raiseError("models_dict must contain keys: " + ", ".join(self.dict_keys))
            if (len(models_dict)-1) != self.n_clusters:
                raiseError("Number of models must match number of clusters")
            self._models = models_dict
        else:
            self._models = {k: None for k in self.dict_keys}

        if training_params_dict is not None:
            if not all(k in training_params_dict.keys() for k in self.dict_keys):
                raiseError("training_params_dict must contain keys: " + ", ".join(self.dict_keys))
            if (len(training_params_dict)-1) != self.n_clusters:
                raiseError("Number of training_params must match number of clusters")
            self.training_params_dict = training_params_dict
        else:
            self.training_params_dict = {k: None for k in self.dict_keys}

        if optimizers_dict is not None:
            if not all(k in optimizers_dict.keys() for k in self.dict_keys):
                raiseError("optimizers_dict must contain keys: " + ", ".join(self.dict_keys))
            if (len(optimizers_dict)-1) != self.n_clusters:
                raiseError("Number of optimizers must match number of clusters")
            self.optimizers_dict = optimizers_dict
        else:
            self.optimizers_dict = {k: None for k in self.dict_keys}

        if model_classes_dict is not None:
            if not all(k in model_classes_dict.keys() for k in self.dict_keys):
                raiseError("model_classes_dict must contain keys: " + ", ".join(self.dict_keys))
            if (len(model_classes_dict)-1) != self.n_clusters:
                raiseError("Number of model_classes must match number of clusters")
            self.model_classes_dict = model_classes_dict
        else:
            self.model_classes_dict = {k: None for k in self.dict_keys}

        if models_outputs_dict is not None:
            if not all(k in models_outputs_dict.keys() for k in self.dict_keys):
                raiseError("models_outputs_dict must contain keys: " + ", ".join(self.dict_keys))
            if (len(models_outputs_dict)-1) != self.n_clusters:
                raiseError("Number of model outputs must match number of clusters")
            self.model_outputs_dict = models_outputs_dict
        else:
            self.model_outputs_dict = {k: None for k in self.dict_keys}

    def _get_n_clusters(self):
        r"""
        Number of clusters in the training dataset.
        """
        return len(self._get_cluster_ids())

    def _unscale_cluster_column(self, dataset, col_scaler):
        r"""
        Copy of a dataset with the cluster column unscaled.

        Args:
            dataset (Dataset): Dataset, or None.
            col_scaler (object): Scaler of the cluster column.
        """
        if dataset is None:
            return None
        ds_new = copy.deepcopy(dataset)
        col = ds_new.variables_out[:, self.cluster_col_idx:self.cluster_col_idx + 1]
        ds_new.variables_out[:, self.cluster_col_idx:self.cluster_col_idx + 1] = col_scaler.inverse_transform(col)
        return ds_new

    def _get_cluster_ids(self):
        r"""
        Cluster identifiers in the training dataset, sorted.
        """
        cluster_col = self.train_dataset[:][1][:, self.cluster_col_idx]
        cluster_col_np = cluster_col.detach().cpu().numpy() if hasattr(cluster_col, "detach") else np.asarray(cluster_col)
        unique = np.unique(cluster_col_np)
        return np.rint(unique).astype(np.int64).tolist()
    
    def _create_dataset_dict(self):
        r"""
        Training, validation and test datasets of the classifier and of the regressor of each cluster.
        """
        self.train_dataset_dict, self.valid_dataset_dict, self.test_dataset_dict = {}, {}, {}
        self.train_dataset_dict["classifier"] = self._keep_cluster_column(self.train_dataset)
        self.valid_dataset_dict["classifier"] = self._keep_cluster_column(self.valid_dataset) if self.valid_dataset is not None else None
        self.test_dataset_dict["classifier"] = self._keep_cluster_column(self.test_dataset) if self.test_dataset is not None else None

        for cid in self._get_cluster_ids():
            self.train_dataset_dict[f"regressor_{cid}"] = self._filter_one_cluster(self.train_dataset, cid)
            self.valid_dataset_dict[f"regressor_{cid}"] = self._filter_one_cluster(self.valid_dataset, cid) if self.valid_dataset is not None else None
            self.test_dataset_dict[f"regressor_{cid}"] = self._filter_one_cluster(self.test_dataset, cid) if self.test_dataset is not None else None

        return self.train_dataset_dict, self.valid_dataset_dict, self.test_dataset_dict

    def _filter_one_cluster(self, dataset, cluster_id):
        r"""
        Samples of one cluster, without the cluster column.

        Args:
            dataset (Dataset): Dataset.
            cluster_id (int): Cluster identifier.
        """

        def filter_by_cluster(inputs, outputs, cluster_id, cluster_col):
            arr = outputs.detach().cpu().numpy() if hasattr(outputs, "detach") else np.asarray(outputs)
            cluster_vals = np.rint(arr[:, cluster_col]).astype(np.int64)
            cid = int(np.rint(cluster_id))
            return (cluster_vals == cid).tolist()

        ds_filtered = dataset.filter(
            function=filter_by_cluster,
            fn_kwargs={"cluster_id": cluster_id, "cluster_col": self.cluster_col_idx},
            batched=True,
            batch_size=len(dataset),
            return_views=False,
        )
        ds_filtered.remove_column(self.cluster_col_idx, from_variables_out=True)
        return ds_filtered

    def _keep_cluster_column(self, dataset):
        r"""
        Copy of a dataset with only the cluster column as output.

        Args:
            dataset (Dataset): Dataset.
        """
        ds_new = copy.deepcopy(dataset)
        ncols = ds_new[:][1].shape[1]

        i = self.cluster_col_idx
        if i < 0:
            i = ncols + i
        if not (0 <= i < ncols):
            raiseError(f"Invalid output column index {i} for ncols={ncols}")

        for col in range(ncols-1, -1, -1):
            if col != i:
                ds_new.remove_column(col, from_variables_out=True)

        outs = ds_new[:][1]
        if outs.ndim == 1:
            ds_new.variables_out = outs.unsqueeze(1)
        elif outs.ndim == 2 and outs.shape[1] == 1:
            ds_new.variables_out = outs
        else:
            raiseError(f"Expected 1 output column after removal, got shape {tuple(outs.shape)}")
        ds_new.num_channels = 1
        return ds_new

    def _drop_cluster_column(self, dataset):
        r"""
        Copy of a dataset without the cluster column.

        Args:
            dataset (Dataset): Dataset.
        """
        ds_new = copy.deepcopy(dataset)
        ds_new.remove_column(self.cluster_col_idx, from_variables_out=True)
        ds_new.num_channels = ds_new.num_channels - 1
        return ds_new

    @property
    def models(self):
        r"""Dict: The trained models, with the keys ``"classifier"`` and ``"regressor_<cluster id>"``."""
        return self._models

    def run(self):
        r"""
        Run the pipeline: train the classifier that predicts the cluster from the inputs, then one model per cluster.

        Models that already have an output are skipped. If an optimizer is given for a model, it is trained with the optimized parameters.

        Returns:
            Dict: Output of the fit method of each model, with the keys ``"classifier"`` and ``"regressor_<cluster id>"``.
        """
        cluster_ids = self._get_cluster_ids()
        pprint(0, f"Found {len(cluster_ids)} clusters: {cluster_ids}")

        # Train the classifier to predict the cluster from the inputs
        pprint(0, "\n--- Classifier ---")
        if self.model_outputs_dict["classifier"] is None:
            if self.optimizers_dict["classifier"] is not None:
                if self.valid_dataset_dict["classifier"] is None:
                    self.valid_dataset_dict["classifier"] = self.train_dataset_dict["classifier"]
                    raiseWarning("Validation dataset not provided, using train dataset for evaluation on optimization")

                pprint(0, "Optimizing classifier hyperparameters")
                self.optimizers_dict["classifier"].optimization_params["n_classes"] = self.n_clusters
                model_classifier, training_params_classifier = self.model_classes_dict["classifier"].create_optimized_model(
                    train_dataset = self.train_dataset_dict["classifier"],
                    eval_dataset = self.valid_dataset_dict["classifier"],
                    optuna_optimizer = self.optimizers_dict["classifier"],
                )

                self._models["classifier"] = model_classifier
                self.training_params_dict["classifier"] = training_params_classifier
            
            pprint(0, "Training the classifier" + (" with optimized parameters" if self.optimizers_dict["classifier"] is not None else ""))
            model_output_classifier = self._models["classifier"].fit(
                self.train_dataset_dict["classifier"], 
                eval_dataset=self.valid_dataset_dict["classifier"], 
                **self.training_params_dict["classifier"],
            )
            self.model_outputs_dict["classifier"] = model_output_classifier
        
        else:
            pprint(0, "Classifier model already trained, skipping training")

        # Train one model per cluster
        for idx, cid in enumerate(cluster_ids):
            pprint(0, f"\n--- Cluster {cid} ---")
            if self.model_outputs_dict[f"regressor_{cid}"] is None:
                if self.optimizers_dict[f"regressor_{cid}"] is not None:
                    if self.valid_dataset_dict[f"regressor_{cid}"] is None:
                        self.valid_dataset_dict[f"regressor_{cid}"] = self.train_dataset_dict[f"regressor_{cid}"]
                        raiseWarning("Validation dataset not provided, using train dataset for evaluation on optimization")

                    pprint(0, "Optimizing model hyperparameters for this cluster")
                    model_c, training_params_c = self.model_classes_dict[f"regressor_{cid}"].create_optimized_model(
                        train_dataset = self.train_dataset_dict[f"regressor_{cid}"],
                        eval_dataset = self.valid_dataset_dict[f"regressor_{cid}"],
                        optuna_optimizer = self.optimizers_dict[f"regressor_{cid}"],
                    )

                    self._models[f"regressor_{cid}"] = model_c
                    self.training_params_dict[f"regressor_{cid}"] = training_params_c

                pprint(0, "Training the model" + (" with optimized parameters" if self.optimizers_dict[f"regressor_{cid}"] is not None else ""))
                model_output_c = self._models[f"regressor_{cid}"].fit(
                    train_dataset=self.train_dataset_dict[f"regressor_{cid}"], 
                    eval_dataset=self.valid_dataset_dict[f"regressor_{cid}"], 
                    **self.training_params_dict[f"regressor_{cid}"],
                )

                self.model_outputs_dict[f"regressor_{cid}"] = model_output_c

            else:
                pprint(0, f"Model for cluster {cid} already trained, skipping training")

        return self.model_outputs_dict

    def evaluate(
        self, 
        evaluators_dict:    Dict,
        scalers:            List = [None, None], 
        threshold:          float = 0.5, 
        set_to_use:         str = "test", 
        deep:               bool = False, 
        verbose:            bool = True
    ) -> Dict:
        r"""
        Evaluate the classifier, the model of each cluster and the full clustered model on one of the datasets.

        Args:
            evaluators_dict (Dict): Evaluators for each model, with the keys ``"classifier"``, ``"regressor_<cluster id>"`` and ``"full_model"``. A ``None`` entry skips that model.
            scalers (List, optional): Input and output scalers used to scale the data back before computing the metrics, ``None`` or ``[None, None]`` if the data is not scaled (default: ``[None, None]``).
            threshold (float, optional): Probability of cluster 1 above which a binary classifier assigns a sample to it, not used by a multiclass classifier (default: ``0.5``).
            set_to_use (str, optional): Dataset to evaluate, ``"train"``, ``"valid"`` or ``"test"`` (default: ``"test"``).
            deep (bool, optional): Whether to also evaluate the full model on the true and false positives and negatives of the classifier, binary classifier only, under the keys ``"full_model_TP"``, ``"full_model_TN"``, ``"full_model_FP"`` and ``"full_model_FN"``; a group without samples is left out (default: ``False``).
            verbose (bool, optional): Whether to print the metrics (default: ``True``).

        Returns:
            Dict: For each evaluated model, a tuple with its metrics and the list ``[x_true, y_true, y_pred]``.
        """
        if set_to_use == "train":
            if self.train_dataset is None:
                raiseError("Train dataset not provided, cannot evaluate models")
            self.evaluation_dataset = self.train_dataset
            self.evaluation_dataset_dict = self.train_dataset_dict
        elif set_to_use == "valid":
            if self.valid_dataset is None:
                raiseError("Validation dataset not provided, cannot evaluate models")
            self.evaluation_dataset = self.valid_dataset
            self.evaluation_dataset_dict = self.valid_dataset_dict
        else:
            if self.test_dataset is None:
                raiseError("Test dataset not provided, cannot evaluate models")
            self.evaluation_dataset = self.test_dataset
            self.evaluation_dataset_dict = self.test_dataset_dict

        if self.training_params_dict is None:
            raiseError("Training parameters not available, cannot evaluate models")

        input_scaler, output_scaler_regressors = None, None
        if scalers is not None:
            if len(scalers) != 2:
                raiseError("scalers must be a list of two elements: [input_scaler, output_scaler]")
            input_scaler, output_scaler = scalers
            if output_scaler is not None:
                output_scaler_regressors = copy.deepcopy(output_scaler)
                output_scaler_regressors.drop_columns([self.cluster_col_idx])

        cluster_ids = self._get_cluster_ids()

        def _evaluate_model(model, training_params, dataset, evaluators, inputs_scaler, outputs_scaler, verbose=True, kwargs={}):
            y_pred = model.predict(dataset, **training_params)
            x_true, y_true = dataset[:]
            if inputs_scaler is not None:
                x_true = inputs_scaler.inverse_transform(x_true)
            if outputs_scaler is not None:
                y_true = outputs_scaler.inverse_transform(y_true)
                y_pred = outputs_scaler.inverse_transform(y_pred)
            metrics = {}
            for evaluator in evaluators:
                metrics.update(evaluator(y_true, y_pred, **kwargs))
                if verbose:
                    evaluator.print_metrics()
            return metrics, [x_true, y_true, y_pred]

        metrics_dict = {}

        if evaluators_dict["classifier"] is not None:
            if verbose:
                pprint(0, "\nEvaluation of the classifier:")
            metrics_dict["classifier"] = _evaluate_model(
                self._models["classifier"],
                self.training_params_dict["classifier"],
                self.evaluation_dataset_dict["classifier"],
                evaluators_dict["classifier"],
                inputs_scaler = input_scaler,
                outputs_scaler = None,
                kwargs={"given_threshold": threshold},
                verbose = verbose,
            )

        if any(evaluators_dict[f"regressor_{cid}"] is not None for cid in cluster_ids):
            if verbose:
                pprint(0, "\nEvaluation of the regressors per cluster:")
        for idx, cid in enumerate(cluster_ids):
            if evaluators_dict[f"regressor_{cid}"] is not None:
                if verbose:
                    pprint(0, f"\n--- Cluster {cid} ---")
                metrics_dict[f"regressor_{cid}"] = _evaluate_model(
                    self._models[f"regressor_{cid}"],
                    self.training_params_dict[f"regressor_{cid}"],
                    self.evaluation_dataset_dict[f"regressor_{cid}"],
                    evaluators_dict[f"regressor_{cid}"],
                    inputs_scaler = input_scaler,
                    outputs_scaler = output_scaler_regressors,
                    verbose = verbose,
                )

        if evaluators_dict["full_model"] is not None:
            if verbose:
                pprint(0, "\nEvaluation of the full clustered model:")
            probs = self._models["classifier"].predict(self.evaluation_dataset, **self.training_params_dict["classifier"])
            x_true , y_true = self._drop_cluster_column(self.evaluation_dataset)[:]
            y_pred = np.zeros_like(y_true)
            # A binary classifier gives the probability of cluster 1, shape (N, 1); a multiclass classifier one column per cluster
            predicted_class = (probs[:, 0] >= threshold).astype(np.int64) if probs.shape[1] == 1 else np.argmax(probs, axis=1)
            for idx, cid in enumerate(cluster_ids):

                def _mask_filter_fn(inputs, outputs, mask_np):
                    return mask_np.tolist()

                mask = (predicted_class == cid)
                if isinstance(mask, torch.Tensor):
                    mask_np = mask.detach().cpu().numpy().astype(bool)
                else:
                    mask_np = np.asarray(mask, dtype=bool)

                if mask_np.ndim != 1:
                    mask_np = mask_np.reshape(-1)
                if mask_np.size != len(self.evaluation_dataset):
                    raiseError(f"Mask length {mask_np.size} != dataset length {len(self.evaluation_dataset)}")

                evaluation_dataset_c = self.evaluation_dataset.filter(
                    function=_mask_filter_fn,
                    fn_kwargs={"mask_np": mask_np},
                    batched=True,
                    batch_size=len(self.evaluation_dataset),
                    return_views=False,
                )

                evaluation_dataset_c = self._drop_cluster_column(evaluation_dataset_c)
                y_pred[np.flatnonzero(mask_np)] = self._models[f"regressor_{cid}"].predict(evaluation_dataset_c, **self.training_params_dict[f"regressor_{cid}"])

            if input_scaler is not None:
                x_true = input_scaler.inverse_transform(x_true)
            if output_scaler_regressors is not None:
                y_true = output_scaler_regressors.inverse_transform(y_true)
                y_pred = output_scaler_regressors.inverse_transform(y_pred)
            
            metrics = {}
            for evaluator in evaluators_dict["full_model"]:
                metrics.update(evaluator(y_true, y_pred))
                if verbose:
                    evaluator.print_metrics()

            metrics_dict["full_model"] = metrics, [x_true, y_true, y_pred]

        # Error of the models conditioned to the classifier output
        if deep:
            if self.n_clusters != 2:
                raiseWarning("Deep evaluation is only supported for binary classification. Skipping deep evaluation.")
            else: 
                if verbose:
                    pprint(0, "\nDeep evaluation of the full clustered model:")
                y_true_classifier = metrics_dict["classifier"][1][1]
                y_pred_probs_classifier = metrics_dict["classifier"][1][2]
                y_pred_classifier = torch.Tensor([0 if p < threshold else 1 for p in y_pred_probs_classifier.flatten()])

                mask_tp = ( (y_true_classifier.flatten() == 1) & (y_pred_classifier.flatten() == 1) )
                mask_tn = ( (y_true_classifier.flatten() == 0) & (y_pred_classifier.flatten() == 0) )
                mask_fp = ( (y_true_classifier.flatten() == 0) & (y_pred_classifier.flatten() == 1) )
                mask_fn = ( (y_true_classifier.flatten() == 1) & (y_pred_classifier.flatten() == 0) )
                masks = [mask_tp, mask_tn, mask_fp, mask_fn]
                names = ['True Positive', 'True Negative', 'False Positive', 'False Negative']
                keys  = ['TP', 'TN', 'FP', 'FN']

                x_true_model = metrics_dict["full_model"][1][0]
                y_true_model = metrics_dict["full_model"][1][1]
                y_pred_model = metrics_dict["full_model"][1][2]

                for midx, mask in enumerate(masks):
                    if isinstance(mask, torch.Tensor):
                        mask_np = mask.detach().cpu().numpy().astype(bool)
                    else:
                        mask_np = np.asarray(mask, dtype=bool)

                    if mask_np.size != len(self.evaluation_dataset):
                        raiseError(f"Mask length {mask_np.size} != dataset length {len(self.evaluation_dataset)}")
                    # A group without samples (e.g. a classifier without false positives) has no metrics
                    if not mask_np.any():
                        if verbose:
                            pprint(0, f"\nConditioned on {names[midx]}: no samples")
                        continue

                    x_true_cond = x_true_model[mask_np]
                    y_true_cond = y_true_model[mask_np]
                    y_pred_cond = y_pred_model[mask_np]

                    metrics_cond = {}
                    for evaluator in evaluators_dict["full_model"]:
                        metrics_cond.update(evaluator(y_true_cond, y_pred_cond))
                        if verbose:
                            pprint(0, f"\nConditioned on {names[midx]}:")
                            evaluator.print_metrics()

                    metrics_dict[f"full_model_{keys[midx]}"] = metrics_cond, [x_true_cond, y_true_cond, y_pred_cond]

        return metrics_dict
