#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# MLP (Multilayer Perceptron) class.
#
# Last rev: 24/11/2026
#
# Precision: a Dataset keeps the precision it was given, and the data is converted to
# the model's own dtype when it enters the model. The model's dtype is the dtype of its
# weights, next(self.parameters()).dtype: float32 by default, float64 if the model is
# converted after building (.double() or .to(torch.float64)) or built after
# torch.set_default_dtype(torch.float64).

import os, numpy as np, torch, torch.nn as nn

from typing             import Dict, List, Tuple, Callable
from torch.utils.data   import DataLoader

from ..                 import DEVICE, PIN_MEMORY, set_seed
from ..optimizer        import OptunaOptimizer, TrialPruned
from ..loss             import BaseLossFunction, TorchLossAdapter
from ...                import pprint, cr
from ...utils.errors    import raiseWarning, raiseError


class MLP(nn.Module):
    r"""
    Multi-layer perceptron model for regression tasks. The model is based on the PyTorch library `torch.nn` 
    (detailed documentation can be found at https://pytorch.org/docs/stable/nn.html).

    Args:
        input_size (int): Number of input features.
        output_size (int): Number of output features.
        n_layers (int): Number of hidden layers.
        hidden_size (int): Number of neurons in each hidden layer.
        p_dropouts (float, optional): Dropout probability for the hidden layers (default: ``0.0``).
        activation (torch.nn.Module, optional): Activation function to use (default: ``torch.nn.functional.relu``).
        device (torch.device, optional): Device to use (default: ``DEVICE``, CUDA if available).
        initialization (Callable, optional): Initialization function for the weights (default: ``torch.nn.init.xavier_uniform_``).
        initialization_kwargs (Dict, optional): Additional keyword arguments for the initialization function (default: ``{}``).
        seed (int, optional): Seed for reproducibility (default: ``None``).
        model_name (str, optional): Name of the model used as a base for the model name (default: ``"mlp"``).
        verbose (bool, optional): If ``True``, prints the model parameters and total size (default: ``True``).
        **kwargs: Not used.
    """
    def __init__(
        self,
        input_size: int,
        output_size: int,
        n_layers: int,
        hidden_size: int,
        p_dropouts: float = 0.0,
        activation: torch.nn.Module = torch.nn.functional.relu,
        device: torch.device = DEVICE,
        initialization: Callable = torch.nn.init.xavier_uniform_,
        initialization_kwargs: Dict = {},
        seed: int = None,
        model_name: str = "mlp",
        verbose: bool = True,
        **kwargs: Dict,
    ):
        super().__init__()
        if seed is not None:
            set_seed(seed)
        
        self.input_size = input_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.p_dropouts = p_dropouts
        self.activation = activation
        self.device = device
        self.initialization = initialization
        self.initialization_kwargs = initialization_kwargs
        self.seed = seed
        self.model_name = model_name

        self.layers = nn.ModuleList()
        for i in range(self.n_layers + 1):
            in_size = self.input_size if i == 0 else self.hidden_size
            out_size = self.hidden_size
            self.layers.append(nn.Linear(in_size, out_size))
            if self.p_dropouts > 0:
                self.layers.append(nn.Dropout(self.p_dropouts))
        self.oupt = nn.Linear(self.hidden_size, self.output_size)

        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                self.initialization(layer.weight, **self.initialization_kwargs)
                nn.init.zeros_(layer.bias)
        self.initialization(self.oupt.weight, **self.initialization_kwargs)
        nn.init.zeros_(self.oupt.bias)

        self.to(self.device)
        if verbose:
            pprint(0, f"Creating model: {self._model_name}")
            keys_print = [
                "input_size",
                "output_size",
                "n_layers",
                "hidden_size",
                "p_dropouts",
                "activation",
                "device",
                "initialization",
                "initialization_kwargs",
                "seed",
                "model_name",
            ]
            for key in keys_print:
                value = getattr(self, key)
                if callable(value):
                    value = value.__name__
                pprint(0, f"\t{key}: {value}")
            pprint(
                0,
                f"\ttotal_size (trainable parameters): {self._count_n_parameters()}\n"
            )
    
    def forward(self, x):
        r"""
        Do a forward evaluation of the data.

        Args:
            x (torch.Tensor): Input data to the neural network.

        Returns:
            torch.Tensor: Prediction of the neural network.
        """
        for layer in self.layers:
            z = self.activation(layer(x))
            x = z
        z = self.oupt(x)
        return z
    
    @property
    def model_name(self) -> str:
        r"""str: Name of the model, a non empty string."""
        return self._model_name
    
    @model_name.setter
    def model_name(self, value: str) -> None:
        if not isinstance(value, str):
            raiseError("model_name must be a string")
        value = value.strip()
        if not value:
            raiseError("model_name cannot be empty")
        self._model_name = value

    def _count_n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def unpack_batch(self, batch):
        r"""
        Split a batch into its inputs and targets.

        Args:
            batch (tuple): Batch with two (x, y) or four (x, x_neighbors, y, y_neighbors) tensors.

        Returns:
            dict: Dictionary with the keys ``"x"``, ``"x_neighbors"``, ``"y"`` and ``"y_neighbors"``. The neighbors are ``None`` for a batch of two tensors.
        """
        if len(batch) == 2:
            x, y = batch
            return {"x": x,"x_neighbors": None, "y": y, "y_neighbors": None}
        elif len(batch) == 4:
            x, x_neighbors, y, y_neighbors = batch
            return {"x": x, "x_neighbors": x_neighbors, "y": y, "y_neighbors": y_neighbors}
        else:
            raiseError("Unexpected batch format")
    
    @cr('MLP.fit')
    def fit(
        self,
        train_dataset: torch.utils.data.Dataset,
        eval_dataset: torch.utils.data.Dataset = None,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 0.001,
        loss_fn: BaseLossFunction | torch.nn.Module = torch.nn.MSELoss(),
        loss_fn_kwargs: dict = {},
        optimizer_class: torch.optim.Optimizer = torch.optim.Adam,
        scheduler_class: torch.optim.lr_scheduler.LRScheduler = None,
        optimizer_kwargs: dict = {},
        scheduler_kwargs: dict = {},
        dataloader_kwargs: dict = {},
        save_logs_path: str = None,
        print_rate_batch: int = 0,
        print_rate_epoch: int = 1,
        save_best: bool = False,
        **kwargs,
    )-> Dict[str, List[float]]:
        r"""
        Fit the model to the training data. If eval_set is provided, the model will be evaluated on this set after each epoch. 
        
        Args:
            train_dataset (torch.utils.data.Dataset): Training dataset to fit the model.
            eval_dataset (torch.utils.data.Dataset, optional): Evaluation dataset to evaluate the model after each epoch (default: ``None``).
            epochs (int, optional): Number of epochs to train the model (default: ``100``).
            batch_size (int, optional): Batch size for training (default: ``32``).
            lr (float, optional): Learning rate for the optimizer (default: ``0.001``).
            loss_fn (torch.nn.Module, optional): Loss function class to train with (default: ``torch.nn.MSELoss()``).
            loss_fn_kwargs (dict, optional): Additional keyword arguments to pass to the loss function (default: ``{}``).
            optimizer_class (torch.optim.Optimizer, optional): Optimizer class to use (default: ``torch.optim.Adam``).
            scheduler_class (torch.optim.lr_scheduler._LRScheduler, optional): Learning rate scheduler class to use. If ``None``, no scheduler will be used (default: ``None``).
            optimizer_kwargs (dict, optional): Additional keyword arguments to pass to the optimizer (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/optim.html#torch.optim.Optimizer.
            scheduler_kwargs (dict, optional): Additional keyword arguments to pass to the scheduler (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/optim.html#torch.optim.lr_scheduler._LRScheduler.
            dataloader_kwargs (dict, optional): Additional keyword arguments to pass to the dataloader (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader. Overrides the following defaults: ``batch_size`` (taken from the ``batch_size`` argument),``shuffle=True``, ``num_workers=0``, ``pin_memory=PIN_MEMORY`` (``True`` if CUDA is available).
            save_logs_path (str, optional): Path to save the training results. If ``None``, no results will be saved (default: ``None``).
            print_rate_batch (int, optional): Print loss every ``print_rate_batch`` batches (default: ``0``). If set to ``0``, no print will be done.
            print_rate_epoch (int, optional): Print loss every ``print_rate_epoch`` epochs (default: ``1``). If set to ``0``, no print will be done.
            save_best (bool, optional): Whether to save the best model during training (default: ``False``). If ``True``, the model will be saved in the `save_logs_path` directory with the name `best_model_{model_name}.pth`.
            **kwargs: Not used.

        Returns:
            Dict[str, List[float]]: Dictionary containing the training and evaluation results:

                - "train_loss": List of training losses for each epoch.
                - "test_loss": List of evaluation losses for each epoch (if eval_dataset is provided).
                - "lr": List of learning rates for each epoch.
                - "loss_iterations_train": List of training losses for each iteration.
                - "loss_iterations_test": List of evaluation losses for each iteration (if eval_dataset is provided).
                - "grad_norms": List of gradient norms for each iteration.
                - "check": List with a single boolean indicating successful training.
        """
        _dataloader_kwargs = {
            "batch_size": batch_size,
            "shuffle": True,
            "num_workers": 0,
            "pin_memory": PIN_MEMORY,
            **dataloader_kwargs,
        }

        if not hasattr(self, "train_dataloader"):
            self.train_dataloader = DataLoader(train_dataset, **_dataloader_kwargs)
        
        if not hasattr(self, "eval_dataloader") and eval_dataset is not None:
            self.eval_dataloader = DataLoader(eval_dataset, **_dataloader_kwargs)

        if not hasattr(self, "optimizer"):
            self.optimizer = optimizer_class(
                self.parameters(),
                lr=lr,
                **optimizer_kwargs
            )
        if not hasattr(self, "scheduler"):
            if scheduler_class is not None:
                self.scheduler = scheduler_class(
                    self.optimizer,
                    **scheduler_kwargs
                )
            else:
                self.scheduler = None
        
        if hasattr(self, "checkpoint"):
            results_fn = os.path.join(save_logs_path,f"training_results_{self._model_name}.npy")
            if "optimizer" in self.checkpoint:
                self.optimizer.load_state_dict(self.checkpoint["optimizer"])
            if "scheduler" in self.checkpoint and self.scheduler is not None: 
                self.scheduler.load_state_dict(self.checkpoint["scheduler"])
            if os.path.isfile(results_fn):
                results = np.load(results_fn, allow_pickle=True).item()
                train_losses = results["train_loss"].tolist()
                test_losses = results["test_loss"].tolist()
                loss_iterations_train = results["loss_iterations_train"].tolist()
                loss_iterations_test = results["loss_iterations_test"].tolist()
                current_lr_vec = results["lr"].tolist()
                grad_norms = results["grad_norms"].tolist()
        else:
            train_losses = []
            test_losses = []
            loss_iterations_train = []
            loss_iterations_test = []
            current_lr_vec = []
            grad_norms = []

        total_epochs = len(train_losses) + epochs
        self.mname = f"{self._model_name}_{total_epochs:05d}"

        if isinstance(loss_fn, BaseLossFunction):
            pass
        elif isinstance(loss_fn, torch.nn.Module):
            loss_fn = TorchLossAdapter(loss_fn)
        elif callable(loss_fn) and issubclass(loss_fn, BaseLossFunction):
            loss_fn = loss_fn(**loss_fn_kwargs)
        else:
            raiseError("loss_fn must be either a BaseLossFunction, a torch.nn.Module, or a BaseLossFunction callable class")

        def compute_loss(batch, mode="train"):
            batch = self.unpack_batch(batch)
            if mode == "train":
                return loss_fn(self, batch)
            elif mode == "eval":
                preds = self(batch["x"])
                return torch.nn.functional.mse_loss(preds, batch["y"])
            else:
                raiseError(f"Unknown mode: {mode}")

        # Batches keep the dataset precision, the model works in its own dtype
        dtype = next(self.parameters()).dtype
        for epoch in range(1+len(train_losses), 1+total_epochs):
            train_loss = 0.0
            self.train()
            if hasattr(self.train_dataloader.dataset, "train"):
                self.train_dataloader.dataset.train()

            def closure():
                self.optimizer.zero_grad()
                loss_val = compute_loss(batch, mode="train")
                loss_val.backward()
                loss_iterations_train.append(loss_val.item())
                return loss_val

            for b_idx, batch in enumerate(self.train_dataloader):
                batch = tuple(b.to(self.device, dtype=dtype) for b in batch)
                batch_loss = self.optimizer.step(closure).item()
                train_loss += batch_loss
                total_norm = torch.norm(torch.stack([p.grad.norm() for p in self.parameters() if p.grad is not None]))
                grad_norms.append(total_norm.item())
        
                if print_rate_batch != 0 and (b_idx % print_rate_batch) == 0:
                    pprint(
                        0,
                        f"\tBatch {b_idx+1}/{len(self.train_dataloader)}, Train Loss: {batch_loss:.4e}",
                        flush=True
                    )
                    
            train_loss = train_loss / (b_idx + 1)
            train_losses.append(train_loss)

            if self.scheduler is not None:
                self.scheduler.step()
            
            test_loss = 0.0
            if eval_dataset is not None:
                self.eval()
                if hasattr(self.eval_dataloader.dataset, "eval"):
                    self.eval_dataloader.dataset.eval()
                with torch.no_grad():
                    for n_idx, sample in enumerate(self.eval_dataloader):
                        sample = tuple(s.to(self.device, dtype=dtype) for s in sample)
                        loss_val = compute_loss(sample, mode="eval")
                        loss_iterations_test.append(loss_val.item())
                        test_loss += loss_val.item()

                test_loss = test_loss / (n_idx + 1)
                test_losses.append(test_loss)

                if save_best and (len(test_losses) == 1 or test_loss < min(test_losses[:-1])):
                    if save_logs_path is not None:
                        best_model_file = os.path.join(save_logs_path, f"best_model_{self._model_name}.pth")
                        self.save(best_model_file)
                    elif save_best:
                        raiseWarning("The argument save_best is set to True but no save_logs_path is provided. The best model will not be saved.")
            
            current_lr = self.optimizer.param_groups[0]["lr"]
            current_lr_vec.append(current_lr)
            
            if print_rate_epoch != 0 and (epoch % print_rate_epoch) == 0:
                if torch.cuda.is_available():
                    mem_used = torch.cuda.memory_allocated() / (1024**2)  # Memory usage in MB
                    memory_usage_str = f", MEM: {mem_used:.2f} MB"
                else:
                    memory_usage_str = ""
                test_log = f", Test Loss: {test_loss:.4e}" if eval_dataset is not None else ""
                pprint(
                    0,
                    f"\tEpoch {epoch}/{total_epochs}, Train Loss: {train_loss:.4e}{test_log}, "
                    f"LR: {current_lr:.2e}{memory_usage_str}",
                    flush=True
                )

        if hasattr(self.train_dataloader.dataset, "eval"):
                self.train_dataloader.dataset.eval()

        results = {
            "train_loss": np.array(train_losses),
            "test_loss": np.array(test_losses),
            "lr": np.array(current_lr_vec),
            "loss_iterations_train": np.array(loss_iterations_train),
            "loss_iterations_test": np.array(loss_iterations_test),
            "grad_norms": np.array(grad_norms),
            "check": [True],
        }

        if save_logs_path is not None:
            pprint(0, f"\nPrinting losses on path: {save_logs_path}")
            if save_logs_path.endswith(".npy"):
                fn = save_logs_path
            else:
                fn = os.path.join(save_logs_path,f"training_results_{self.mname}.npy")
            np.save(fn, results)

        return results

    @cr('MLP.predict')
    def predict(
        self, 
        X: torch.utils.data.Dataset, 
        return_targets: bool = False,
        dataloader_kwargs: dict = {},
        **kwargs,
    ):
        r"""
        Predict the target values for the input data. The dataset is loaded to a DataLoader with the provided keyword arguments. 
        The model is set to evaluation mode and the predictions are made using the input data. 
        To make a prediction from a torch tensor, use the `__call__` method directly.

        Args:
            X (torch.utils.data.Dataset): The dataset whose target values are to be predicted using the input data.
            return_targets (bool, optional): If ``True``, the true target values will be returned along with the predictions (default: ``False``).
            dataloader_kwargs (dict, optional): Additional keyword arguments to pass to the dataloader (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader. Overrides the following defaults: ``batch_size=256`` ,``shuffle=False``, ``num_workers=0``, ``pin_memory=PIN_MEMORY`` (``True`` if CUDA is available).
            **kwargs: Only ``batch_size`` is used, as the default batch size of the dataloader.
 
        Returns:
            np.ndarray or tuple[np.ndarray, np.ndarray]: The predictions, and the true target values if ``return_targets`` is ``True``.
        """

        _dataloader_kwargs = {
            "batch_size": kwargs.get("batch_size", 256),
            "shuffle": False,
            "num_workers": 0,
            "pin_memory": PIN_MEMORY,
            **dataloader_kwargs,
        }

        predict_dataloader = DataLoader(X, **_dataloader_kwargs)
        if hasattr(predict_dataloader.dataset, "eval"):
            predict_dataloader.dataset.eval()

        total_rows = len(predict_dataloader.dataset)
        num_columns = self.output_size
        all_predictions = np.empty((total_rows, num_columns))
        all_targets = np.empty((total_rows, num_columns))

        self.eval()
        start_idx = 0
        with torch.no_grad():
            for x, y in predict_dataloader:
                output = self(x.to(self.device, dtype=next(self.parameters()).dtype))
                batch_size = x.size(0)
                end_idx = start_idx + batch_size
                all_predictions[start_idx:end_idx, :] = output.cpu().numpy()
                if return_targets:
                    all_targets[start_idx:end_idx, :] = y.cpu().numpy()
                start_idx = end_idx

        if return_targets:
            return all_predictions, all_targets
        else:
            return all_predictions

    def _define_checkpoint(self):
        return {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "p_dropouts": self.p_dropouts,
            "activation": self.activation,
            "device": self.device,
            "initialization": self.initialization,
            "initialization_kwargs": self.initialization_kwargs,
            "seed": self.seed,
            "model_name": self._model_name,
            "state_dict": self.state_dict(),
        }

    def save(
        self, 
        path: str,
        save_only_model: bool = False
    ):
        r"""
        Save the model to a checkpoint file.

        Args:
            path (str): Path to save the model. It can be either a path to a directory or a file name. 
            save_only_model (bool, optional): If ``True``, only the model state will be saved. If ``False``, the optimizer and scheduler states will also be saved (default: ``False``).
        """
        self.checkpoint = self._define_checkpoint()

        if not save_only_model:
            self.checkpoint["optimizer"] = self.optimizer.state_dict()
            if self.scheduler is not None:
                self.checkpoint["scheduler"] = self.scheduler.state_dict()
        
        if os.path.isdir(path):
            filename = "/" + str(self.mname) + ".pth"
            path = path + filename
        torch.save(self.checkpoint, path)

    @classmethod
    def load(
        cls, 
        path: str,
        device: torch.device = DEVICE,
        verbose: bool = True,
    ):
        r"""
        Load the model from a checkpoint file. Does not require the model to be instantiated.

        Args:
            path (str): Path to the file to load the model from.
            device (torch.device, optional): Device to use (default: ``DEVICE``, CUDA if available).
            verbose (bool, optional): If ``True``, prints the model parameters and total size after loading (default: ``True``).

        Returns:
            MLP: The loaded model with the trained weights.
        """
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        raiseWarning("The model has been loaded with weights_only set to False. According with torch documentation, this is not recommended if you do not trust the source of your saved model, as it could lead to arbitrary code execution.")
        checkpoint['device'] = device
        model = cls(
            checkpoint["input_size"],
            checkpoint["output_size"],
            checkpoint["n_layers"],
            checkpoint["hidden_size"],
            checkpoint["p_dropouts"],
            checkpoint["activation"],
            checkpoint["device"],
            checkpoint["initialization"],
            checkpoint["initialization_kwargs"],
            checkpoint["seed"],
            checkpoint["model_name"],
            verbose=verbose,
        )
        
        model.load_state_dict(checkpoint["state_dict"])
        model.checkpoint = checkpoint
        return model
    
    @classmethod
    @cr('MLP.create_optimized_model')
    def create_optimized_model(
        cls, 
        train_dataset: torch.utils.data.Dataset, 
        eval_dataset: torch.utils.data.Dataset, 
        optuna_optimizer: OptunaOptimizer,
        **kwargs,
    ) -> Tuple[nn.Module, Dict]:
        r"""
        Create an optimized model using Optuna. The model is trained on the training dataset and evaluated on the validation dataset.
        
        Args:
            train_dataset (torch.utils.data.Dataset): The training dataset.
            eval_dataset (torch.utils.data.Dataset): The evaluation dataset.
            optuna_optimizer (OptunaOptimizer): The optimizer to use for optimization.
            **kwargs: Additional keyword arguments.

        Returns:
            Tuple [MLP, Dict]: The optimized model and the optimization parameters.

        Example:
            >>> from pyLOM.NN import MLP, OptunaOptimizer
            >>> # Split the dataset
            >>> train_dataset, eval_dataset = dataset.get_splits([0.8, 0.2])
            >>> 
            >>> # Define the optimization parameters
            >>> optimization_params = {
            >>>     "lr": (0.00001, 0.01), # optimizable parameter
            >>>     "epochs": 50, # fixed parameter
            >>>     "n_layers": (1, 4),
            >>>     "batch_size": (128, 512),
            >>>     "hidden_size": (200, 400),
            >>>     "p_dropouts": (0.1, 0.5),
            >>>     "num_workers": 0,
            >>>     'print_rate_epoch': 5
            >>> }
            >>>
            >>> # Define the optimizer
            >>> optimizer = OptunaOptimizer(
            >>>     optimization_params=optimization_params,
            >>>     n_trials=5,
            >>>     direction="minimize",
            >>>     pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5, interval_steps=1),
            >>>     save_dir=None,
            >>> )
            >>>
            >>> # Create the optimized model
            >>> model, optimization_params = MLP.create_optimized_model(train_dataset, eval_dataset, optimizer)
            >>> 
            >>> # Fit the model
            >>> model.fit(train_dataset, eval_dataset, **optimization_params)
        """
        optimization_params = optuna_optimizer.optimization_params
        input_dim, output_dim = train_dataset[0][0].shape[0], train_dataset[0][1].shape[0]
        
        def suggest_value(name, space, trial):
            if isinstance(space, dict):
                suggested_dict = {}
                for key, subspace in space.items():
                    full_name = f"{name}.{key}"
                    suggested_dict[key] = suggest_value(full_name, subspace, trial)
                return suggested_dict
            
            if isinstance(space, (tuple, list)):
                low, high = space
                if isinstance(low, int) and isinstance(high, int):
                    
                    def is_power_of_2(n):
                        return n > 0 and (n & (n - 1)) == 0
                    
                    if is_power_of_2(low) and is_power_of_2(high):
                        power_low = int(np.log2(low))
                        power_high = int(np.log2(high))
                        power_diff = power_high - power_low
                        
                        if power_diff > 1:
                            choices = [2**p for p in range(power_low, power_high + 1)]
                            return trial.suggest_categorical(name, choices)
                    
                    use_log = (high / max(1, low)) >= 1000
                    return trial.suggest_int(name, low, high, log=use_log)

                if isinstance(low, float) and isinstance(high, float):
                    
                    def generate_geometric_grid_towards_one(low, high, tol=1e-4, decimals=4):
                        ratio = 1 - low / high
                        values = [round(low, decimals)]
                        current = low

                        max_points = 1000

                        for _ in range(max_points):
                            step = (high - current) * ratio
                            current = current + step
                            current = min(current, high)
                            current = round(current, decimals)
                            if current == values[-1]:
                                break

                            values.append(current)

                            if (high - current) <= tol:
                                break

                        return values
                    
                    if high == 1.0 and (1.0 - low) < 0.2:
                        choices = generate_geometric_grid_towards_one(low, high)
                        return trial.suggest_categorical(name, choices)

                    use_log = (high / max(1e-12, low)) >= 1000
                    return trial.suggest_float(name, low, high, log=use_log)

            return space
        
        def optimization_function(trial) -> float:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            model = None

            try: 
                training_params = {}       
                for key, params in optimization_params.items():
                    training_params[key] = suggest_value(key, params, trial)
                training_params["save_logs_path"] = None
                
                model = cls(input_dim, output_dim, verbose=False, **training_params)
                if optuna_optimizer.pruner is not None:
                    epochs = training_params["epochs"]
                    training_params["epochs"] = 1
                    for epoch in range(epochs):
                        results = model.fit(train_dataset, eval_dataset, **training_params)
                        loss_val = results["test_loss"][-1]
                        trial.report(loss_val, epoch)
                        if trial.should_prune(): 
                            raise TrialPruned()
                else:
                    results = model.fit(train_dataset, eval_dataset, **training_params)
                    loss_val = results["test_loss"][-1]
                
                return loss_val
            
            except RuntimeError as e:
                if "out of memory" in str(e) or "MEMORY" in str(e).upper():
                    pprint(0, f"Trial {trial.number} failed due to out of memory error. Pruning the trial.")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise TrialPruned()
                raise

            finally:
                if model is not None:
                    del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        best_params = optuna_optimizer.optimize(objective_function=optimization_function)

        # Update params with best ones
        OptunaOptimizer.apply_to(optimization_params, optimized_params=best_params)
        
        return cls(input_dim, output_dim, **optimization_params), optimization_params


class MLP_JIT(MLP):
    r"""
    Multi-layer perceptron model for regression tasks. The model is based on the PyTorch library `torch.nn` 
    (detailed documentation can be found at https://pytorch.org/docs/stable/nn.html).

    Class adapted for JIT compiling with `torch.jit.script`.

    Args:
        input_size (int): Number of input features.
        output_size (int): Number of output features.
        n_layers (int): Number of hidden layers.
        hidden_size (int): Number of neurons in each hidden layer.
        p_dropouts (float, optional): Dropout probability for the hidden layers (default: ``0.0``).
        activation (torch.nn.Module, optional): Activation function to use (default: ``torch.nn.functional.relu``).
        device (torch.device, optional): Device to use (default: ``DEVICE``, CUDA if available).
        initialization (Callable, optional): Initialization function for the weights (default: ``torch.nn.init.xavier_uniform_``).
        initialization_kwargs (Dict, optional): Additional keyword arguments for the initialization function (default: ``{}``).
        seed (int, optional): Seed for reproducibility (default: ``None``).
        model_name (str, optional): Name of the model used as a base for the model name (default: ``"mlp"``).
        verbose (bool, optional): If ``True``, prints the model parameters and total size (default: ``True``).
        **kwargs: Not used.
    """
    @property
    def model_name(self) -> str:
        r"""str: Name of the model, a non empty string."""
        return self._model_name
    
    @model_name.setter
    def model_name(self, value: str) -> None:
        self._model_name = value.strip()