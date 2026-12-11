#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# KAN (Kolmogorov-Arnold Network) class.
#
# Last rev: 08/12/2026
#
# Precision: a Dataset keeps the precision it was given, and the data is converted to
# the model's own dtype when it enters the model. The model's dtype is the dtype of its
# weights, next(self.parameters()).dtype: float32 by default, float64 if the model is
# converted after building (.double() or .to(torch.float64)) or built after
# torch.set_default_dtype(torch.float64).

import os, math, types, pickle, inspect, numbers, numpy as np, torch, torch.nn as nn, torch.optim as optim

from typing                 import Dict, Tuple
from torch.utils.data       import DataLoader, RandomSampler, SequentialSampler, BatchSampler

from ..                     import DEVICE, PIN_MEMORY, set_seed
from ..optimizer            import OptunaOptimizer, run_trial
from ..utils                import suggest_params
from ..utils.optuna_utils   import trial_params as _trial_params, _flatten_params
from ...                    import pprint, cr
from ...utils.errors        import raiseWarning, raiseError
from ..utils.callbacks      import EarlyStopper
from ..utils.deploy         import export, _random_input


# Rows per forward pass when fit evaluates the model (the evaluation does not depend on the training batch size)
_EVAL_BATCH_SIZE = 8192
# Standard deviation, times sqrt(input_dim), of the coefficients of degree >= 2 with init="linear"
_LINEAR_INIT_HIGH_STD = 0.01
_INITS = ("default", "linear")
_ISSUED_WARNINGS = set()
# Parameters of the search space that are always fixed values: input_domain is a (low, high) pair, not a range to search
_FIXED_PARAMS = ("input_domain",)


def _warn_once(message):
    if message not in _ISSUED_WARNINGS:
        _ISSUED_WARNINGS.add(message)
        raiseWarning(message)


def _parameter_names(*functions):
    names = set()
    for function in functions:
        for name, parameter in inspect.signature(function).parameters.items():
            if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                names.add(name)
    names.discard("self")
    return names


def _check_kwargs(kwargs, valid, caller):
    r"""
    ``KAN.__init__`` and ``KAN.fit`` receive each other's arguments in ``**kwargs``, because ``Pipeline`` and
    ``create_optimized_model`` pass the same dictionary to both. Any other name is a mistake and is not ignored.
    """
    unknown = sorted(set(kwargs) - valid)
    if unknown:
        raiseError(f"{caller} got unexpected arguments: {', '.join(unknown)}. Valid arguments are: {', '.join(sorted(valid))}")


def _create_dataloader(dataset, batch_size, shuffle, drop_last=False, generator=None, **kwargs):
    r"""
    ``DataLoader`` that reads each batch with a single ``dataset[indices]`` call when the dataset supports it, as
    ``pyLOM.NN.Dataset``, ``Subset`` and ``TensorDataset`` do, instead of one ``__getitem__`` per sample and a collate.
    The batches and their order are the same as with ``DataLoader(dataset, batch_size, shuffle, ...)``.
    """
    batched = not any(key in kwargs for key in ("sampler", "batch_sampler", "collate_fn"))
    if batched:
        try:
            x, y = dataset[[0, 1]] if len(dataset) > 1 else dataset[[0]]
            batched = torch.is_tensor(x) and torch.is_tensor(y) and len(x) == len(y) == min(len(dataset), 2)
        except Exception:
            batched = False
    if not batched:
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, generator=generator, **kwargs)
    sampler = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, sampler=BatchSampler(sampler, batch_size, drop_last), batch_size=None, generator=generator, **kwargs)


class _CheckpointUnpickler(pickle.Unpickler):
    r"""
    Unpickler for checkpoints that store the layer class itself, as those saved by previous versions. The class is taken
    from this module whatever the import path used when saving (e.g. ``pyLowOrder.pyLOM.NN.architectures.kan``).
    """
    def find_class(self, module, name):
        if module.endswith("pyLOM.NN.architectures.kan") and name in globals():
            return globals()[name]
        return super().find_class(module, name)


_checkpoint_pickle = types.ModuleType("kan_checkpoint_pickle")
_checkpoint_pickle.Unpickler = _CheckpointUnpickler
_checkpoint_pickle.load = pickle.load


class KAN(nn.Module):
    r"""
    KAN (Kolmogorov-Arnold Network) model for regression tasks. This model is based on https://arxiv.org/abs/2404.19756, inspired by the Kolmogorov-Arnold representation theorem.
    Each layer learns a polynomial function of each input for each output (Chebyshev or Jacobi basis), and the model is ``input -> [hidden -> dropout] x n_layers -> output``.

    Args:
        input_size (int): The number of input features.
        output_size (int): The number of output features.
        n_layers (int): The number of hidden layers.
        hidden_size (int): The number of neurons in the hidden layers.
        layer_type (nn.Module): The type of layer to use in the model. It can be one of the following: ``JacobiLayer``, ``ChebyshevLayer``, or their names as strings.
        degree (int, optional): The degree of the polynomial for the layers (default: ``5``).
        p_dropouts (float, optional): The dropout probability (default: ``0.0``).
        device (torch.device, optional): The device where the model is loaded (default: ``DEVICE``, CUDA if available).
        seed (int, optional): The random seed for reproducibility (default: ``None``).
        model_name (str, optional): The name of the model (default: ``"kan"``).
        verbose (bool, optional): Whether to print the model information (default: ``True``).
        layer_kwargs (dict, optional): Additional keyword arguments for the layers, e.g. ``{"a": 0.5, "b": 0.5}`` for ``JacobiLayer`` (default: ``None``).
        input_domain (Tuple[float, float], optional): Range of the input data, which the first layer maps onto [-1, 1], where the polynomials are defined. Use ``(0, 1)`` for inputs scaled with ``MinMaxScaler``. If ``None``, the inputs are used as they are (default: ``None``).
        tanh_between_layers (bool, optional): Whether to apply ``tanh`` to the inputs of the hidden and output layers, which keeps them in [-1, 1]. Without it the model is an unbounded polynomial, which can overflow in deep or high-degree networks (default: ``False``).
        init (str, optional): Initialization of the coefficients: ``"default"``, normal with standard deviation 1/(n_in (degree + 1)), or ``"linear"``, where each layer starts close to a random linear map so that the signal does not vanish with depth (default: ``"default"``).
        **kwargs: Arguments of ``fit``, which are ignored here so that the same dictionary can be passed to both methods.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        n_layers: int,
        hidden_size: int,
        layer_type,
        degree = 5,
        p_dropouts: float = 0.0,
        device: torch.device = DEVICE,
        seed: int = None, 
        model_name: str = "kan",
        verbose: bool = True,
        layer_kwargs: Dict = None,
        input_domain: Tuple[float, float] = None,
        tanh_between_layers: bool = False,
        init: str = "default",
        **kwargs: Dict,
    ):
        super().__init__()
        _check_kwargs(kwargs, _parameter_names(KAN.fit), f"{type(self).__name__}.__init__")
        if seed is not None:
            set_seed(seed)

        layer_kwargs = dict(layer_kwargs) if layer_kwargs is not None else {}
        if "degree" in layer_kwargs:
            _warn_once("Passing the degree in layer_kwargs is deprecated, use the degree argument instead")
            degree = layer_kwargs.pop("degree")
        if isinstance(layer_type, str):
            if layer_type not in _LAYER_TYPES:
                raiseError(f"Unknown layer_type '{layer_type}', available options are: {', '.join(_LAYER_TYPES)}")
            layer_type = _LAYER_TYPES[layer_type]
        
        self.input_size = input_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.layer_type = layer_type
        self.degree = degree
        self.p_dropouts = p_dropouts
        self.device = device
        self.seed = seed
        self.model_name = model_name
        self.layer_kwargs = layer_kwargs
        self.input_domain = _as_domain(input_domain)
        self.tanh_between_layers = tanh_between_layers
        self.init = init

        # Hidden layers with dropout
        hidden_layers = []
        for _ in range(self.n_layers):
            hidden_layers.append(self._create_layer(self.hidden_size, self.hidden_size, tanh=self.tanh_between_layers))
            hidden_layers.append(nn.Dropout(p=self.p_dropouts))

        self.kan_layers = nn.ModuleList(hidden_layers)

        # Input and output layers
        self.input = self._create_layer(self.input_size, self.hidden_size, domain=self.input_domain)
        self.output = self._create_layer(self.hidden_size, self.output_size, tanh=self.tanh_between_layers)

        self.to(self.device)
        if verbose:
            pprint(0, f"Creating model KAN: {self._model_name}")
            keys_print = [
                "input_size",
                "output_size",
                "n_layers",
                "hidden_size",
                "layer_type",
                "degree",
                "layer_kwargs",
                "p_dropouts",
                "input_domain",
                "tanh_between_layers",
                "init",
                "seed",
                "device",
            ]
            for key in keys_print:
                pprint(0, f"\t{key}: {getattr(self, key)}")
            pprint(0,
                f"\ttotal_size (trained params):\t{sum(p.numel() for p in self.parameters() if p.requires_grad)}"
            )

    def _create_layer(self, input_dim, output_dim, domain=None, tanh=False):
        # The options are only passed when used, so that layer classes without them keep working
        kwargs = dict(self.layer_kwargs)
        if self.init != "default":
            kwargs["init"] = self.init
        if domain is not None:
            kwargs["domain"] = domain
        if tanh:
            kwargs["tanh"] = True
        return self.layer_type(input_dim, output_dim, self.degree, **kwargs)

    def forward(self, x):
        r"""
        Do a forward evaluation of the data.

        Args:
            x (torch.Tensor): Input data to the neural network.

        Returns:
            torch.Tensor: Prediction of the neural network.
        """
        x = self.input(x)
        for layer in self.kan_layers:
            x = layer(x)
        x = self.output(x)
        return x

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

    @cr("KAN.fit")
    def fit(
        self,
        train_dataset: torch.utils.data.Dataset,
        eval_dataset: torch.utils.data.Dataset = None,
        batch_size: int = 32,
        epochs: int = 100,
        lr: float = 0.001,
        optimizer_class=optim.Adam,
        scheduler_class: optim.lr_scheduler.LRScheduler | None = None,
        opti_kwargs={},
        scheduler_kwargs: dict = {},
        dataloader_kwargs: dict = {},
        scheduler_step_on_epoch: bool = True,
        print_eval_rate: int = 2,
        loss_fn=nn.MSELoss(),
        save_logs_path=None,
        verbose: bool = True,
        max_norm_grad=float("inf"),
        save_best: bool = False,
        early_stopping_patience: int = None,
        **kwargs,
    ):
        r"""
        Train the model using the provided training dataset. Calling ``fit`` again continues the training with the same optimizer and scheduler.

        Args:
            train_dataset (torch.utils.data.Dataset): The training dataset.
            eval_dataset (torch.utils.data.Dataset, optional): The evaluation dataset (default: ``None``).
            batch_size (int, optional): The batch size (default: ``32``).
            epochs (int, optional): The number of epochs to train the model (default: ``100``).
            lr (float, optional): The learning rate of the optimizer (default: ``0.001``).
            optimizer_class (torch.optim, optional): The optimizer to use. Available all optimizers from PyTorch except AdaDelta (default: ``optim.Adam``).
            scheduler_class (torch.optim.lr_scheduler._LRScheduler, optional): Learning rate scheduler class to use. If ``None``, no scheduler will be used (default: ``None``). ``ReduceLROnPlateau`` is stepped with the evaluation loss each time the model is evaluated, or with the training loss every epoch if there is no ``eval_dataset``.
            opti_kwargs (dict, optional): Additional keyword arguments to pass to the optimizer (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/optim.html#torch.optim.Optimizer.
            scheduler_kwargs (dict, optional): Additional keyword arguments to pass to the scheduler (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/optim.html#torch.optim.lr_scheduler._LRScheduler.
            dataloader_kwargs (dict, optional): Additional keyword arguments to pass to the dataloader (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader. Overrides the following defaults: ``batch_size`` (taken from the ``batch_size`` argument),``shuffle=True``, ``num_workers=0``, ``pin_memory=PIN_MEMORY`` (``True`` if CUDA is available).
            scheduler_step_on_epoch (bool, optional): Whether to step the scheduler every epoch (default: ``True``). If ``False``, the scheduler will be stepped every batch.
            print_eval_rate (int, optional): The model is evaluated on ``eval_dataset`` every ``print_eval_rate`` epochs and at the last one. If set to 0, it is only evaluated at the last epoch (default: ``2``).
            loss_fn (torch.nn.Module, optional): The loss function, called as ``loss_fn(prediction, target)`` and averaged over the batch (default: ``nn.MSELoss()``).
            save_logs_path (str, optional): Path to save the training and evaluation losses, either a ``.npy`` file or a directory (default: ``None``). The file is overwritten, unless the call continues a previous training, whose losses are then extended.
            verbose (bool, optional): Whether to print the training information (default: ``True``).
            max_norm_grad (float, optional): The maximum norm of the gradients. ``inf`` or ``None`` disable the clipping (default: ``float('inf')``).
            save_best (bool, optional): Whether to save the model of the epoch with the lowest evaluation loss of this call to ``fit``, as ``best_model_<model_name>.pth`` in the folder of ``save_logs_path``. The file is written each time the evaluation loss improves, with the optimizer and scheduler states of that epoch. Only the evaluated epochs are compared (see ``print_eval_rate``). The model in memory is the one of the last epoch (default: ``False``).
            early_stopping_patience (int, optional): Stop the training when the evaluation loss has not improved for this number of evaluations, with ``pyLOM.NN.EarlyStopper(patience=early_stopping_patience)`` (an evaluation whose loss equals the best one exactly only counts if the training loss increased since the previous evaluation). The patience counts evaluations, not epochs: with ``print_eval_rate=k``, the training stops after up to ``k * early_stopping_patience`` epochs without improvement. ``None`` disables it (default: ``None``).
            **kwargs: Arguments of the constructor, which are ignored here so that the same dictionary can be passed to both methods.

        Returns:
            Dict[str, np.ndarray]: Dictionary containing the training and evaluation results:
                - "train_loss": Mean training loss of each epoch.
                - "test_loss": Loss on ``eval_dataset`` at each evaluation, averaged over all its samples.
                - "lr": Learning rate at the end of each epoch.
                - "loss_iterations_train": Training loss of each batch.
                - "loss_iterations_test": Evaluation loss of each evaluation batch.
                - "grad_norms": Norm of the gradients of each batch, before clipping.
                - "check": List with a single boolean indicating successful training.

            The training stops at the end of the first epoch whose training or evaluation loss is not finite.
            ``save_best`` and ``early_stopping_patience`` need ``eval_dataset``, and ``save_best`` also needs ``save_logs_path``: without them, they are ignored with a warning.
        """
        _check_kwargs(kwargs, _parameter_names(*(c.__init__ for c in type(self).__mro__ if issubclass(c, KAN))), f"{type(self).__name__}.fit")

        _dataloader_kwargs = {
            "batch_size": batch_size,
            "shuffle": True,
            "num_workers": 0,
            "pin_memory": PIN_MEMORY,
            **dataloader_kwargs,
        }
        train_loader = _create_dataloader(train_dataset, **_dataloader_kwargs)
        if len(train_loader) == 0:
            raiseError("The training dataset has no batches")
        eval_loader = None
        if eval_dataset is not None:
            eval_loader = _create_dataloader(
                eval_dataset,
                **{**_dataloader_kwargs, "batch_size": max(_dataloader_kwargs["batch_size"], _EVAL_BATCH_SIZE), "shuffle": False, "drop_last": False},
            )
            if len(eval_loader) == 0:
                raiseError("The evaluation dataset is empty")

        if early_stopping_patience is not None and not (isinstance(early_stopping_patience, numbers.Integral) and early_stopping_patience > 0):
            raiseError(f"early_stopping_patience must be a positive integer or None, got {early_stopping_patience}")
        if eval_loader is None and (save_best or early_stopping_patience is not None):
            raiseWarning("save_best and early_stopping_patience need an eval_dataset: they are ignored")
            save_best, early_stopping_patience = False, None
        best_model_file = None
        if save_best:
            if save_logs_path is None:
                raiseWarning("save_best needs a save_logs_path: the model of the best epoch is not saved")
            else:
                best_model_dir = os.path.dirname(save_logs_path) if save_logs_path.endswith(".npy") else save_logs_path
                best_model_file = os.path.join(best_model_dir, f"best_model_{self._model_name}.pth")
                os.makedirs(best_model_dir or ".", exist_ok=True)

        if verbose:
            pprint(0, "")
            pprint(0, f"TRAINING MODEL {self._model_name}")
            pprint(0, "")
            pprint(0, "Conditions:")
            pprint(0, f"\tepochs:     {epochs}")
            pprint(0, f"\tbatch size: {batch_size}")
            pprint(0, f"\toptimizer class:  {optimizer_class}")
            pprint(0, f"\tscheduler:  {scheduler_class}")
            pprint(0, f"\tloss_fn:  {loss_fn}")
            pprint(0, f"\tsave_path:  {save_logs_path}")
            pprint(0, "\t")
            pprint(0, "Scheduler conditions:")
            for key, value in sorted(scheduler_kwargs.items()):
                if isinstance(value, dict):
                    pprint(0, f"\t{key}:")
                    for subkey, subvalue in sorted(value.items()):
                        pprint(0, f"\t{subkey}: {subvalue}")
                else:
                    pprint(0, f"\t{key}: {value}")
            pprint(0, "   ")
            pprint(0, "Dataloader conditions:")
            for key, value in sorted(_dataloader_kwargs.items()):
                if isinstance(value, dict):
                    pprint(0, f"\t{key}:")
                    for subkey, subvalue in sorted(value.items()):
                        pprint(0, f"\t{subkey}: {subvalue}")
                else:
                    pprint(0, f"\t{key}: {value}")
            pprint(0, "   ")
        
        # Training continues when the optimizer state comes from a previous call or from a loaded checkpoint
        continuing = hasattr(self, "optimizer") or hasattr(self, "optimizer_state_dict")
        if hasattr(self, "optimizer"):
            if type(self.optimizer) is not optimizer_class or self.optimizer.defaults.get("lr") != lr:
                raiseWarning("fit continues the previous training with its optimizer: the optimizer_class and lr arguments are ignored")
        else:
            self.optimizer = optimizer_class(
                self.parameters(),
                lr=lr,
                **opti_kwargs
            )

        if getattr(self, "scheduler", None) is None:
            if scheduler_class is not None:
                self.scheduler = scheduler_class(
                    self.optimizer,
                    **scheduler_kwargs
                )
            else:
                self.scheduler = None

        if hasattr(self, "optimizer_state_dict"):
            self.optimizer.load_state_dict(self.optimizer_state_dict)
            del self.optimizer_state_dict
            restored_lr = self.optimizer.param_groups[0]["lr"]
            if restored_lr != lr:
                raiseWarning(f"Training resumes from the loaded optimizer state, with learning rate {restored_lr:.3e} instead of lr={lr:.3e}")

        if hasattr(self, "scheduler_state_dict"):
            if self.scheduler is not None:
                self.scheduler.load_state_dict(self.scheduler_state_dict)
            else:
                raiseWarning("The loaded scheduler state is discarded because no scheduler_class was given")
            del self.scheduler_state_dict

        train_losses = []
        test_losses = []
        loss_iterations_train = []
        loss_iterations_test = []
        current_lr_vec = []
        grad_norms = []

        params = [p for p in self.parameters() if p.requires_grad]
        # Batches keep the dataset precision, the model works in its own dtype
        dtype = params[0].dtype
        clip_grads = max_norm_grad is not None and math.isfinite(max_norm_grad)
        plateau_scheduler = isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau)

        best_loss, best_epoch = math.inf, None
        stopper = EarlyStopper(patience=early_stopping_patience) if early_stopping_patience is not None else None
        prev_train_loss = math.inf  # Training loss at the previous evaluation

        grad_norm = None
        def closure():
            nonlocal grad_norm
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = loss_fn(outputs, targets)
            loss.backward()
            if clip_grads:
                grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm_grad)
            else:
                grad_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in params if p.grad is not None]))
            return loss

        for epoch in range(epochs):
            self.train()
            batch_losses, batch_norms, batch_sizes = [], [], []
            for inputs, targets in train_loader:
                inputs = inputs.to(self.device, dtype, non_blocking=True)
                targets = targets.to(self.device, dtype, non_blocking=True)
                batch_losses.append(self.optimizer.step(closure).detach())
                batch_norms.append(grad_norm)
                batch_sizes.append(len(inputs))
                if self.scheduler is not None and not scheduler_step_on_epoch and not plateau_scheduler:
                    self.scheduler.step()

            # The losses and gradient norms stay on the device during the epoch: one synchronization per epoch
            batch_stats = torch.stack([torch.stack(batch_losses).double(), torch.stack(batch_norms).double()]).cpu().numpy()
            loss_iterations_train.extend(batch_stats[0].tolist())
            grad_norms.extend(batch_stats[1].tolist())
            train_loss = float(np.average(batch_stats[0], weights=batch_sizes))
            train_losses.append(train_loss)
            diverged = not math.isfinite(train_loss)

            test_loss = None
            last_epoch = epoch == epochs - 1
            if eval_loader is not None and (diverged or last_epoch or (print_eval_rate > 0 and (epoch + 1) % print_eval_rate == 0)):
                self.eval()
                eval_losses, eval_sizes = [], []
                with torch.no_grad():
                    for x, y in eval_loader:
                        x = x.to(self.device, dtype, non_blocking=True)
                        y = y.to(self.device, dtype, non_blocking=True)
                        eval_losses.append(loss_fn(self(x), y))
                        eval_sizes.append(len(x))
                eval_losses = torch.stack(eval_losses).double().cpu().numpy()
                loss_iterations_test.extend(eval_losses.tolist())
                test_loss = float(np.average(eval_losses, weights=eval_sizes))
                test_losses.append(test_loss)
                diverged = diverged or not math.isfinite(test_loss)

            if self.scheduler is not None and not diverged:
                if plateau_scheduler:
                    if eval_loader is None:
                        self.scheduler.step(train_loss)
                    elif test_loss is not None:
                        self.scheduler.step(test_loss)
                elif scheduler_step_on_epoch:
                    self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]
            current_lr_vec.append(current_lr)

            # Saved after the scheduler step, so that a training resumed from this file continues with the next epoch
            stop_early = False
            if test_loss is not None:
                if test_loss < best_loss:
                    best_loss, best_epoch = test_loss, epoch
                    if best_model_file is not None:
                        self.save(best_model_file)
                stop_early = stopper is not None and stopper.early_stop(test_loss, prev_train_loss, train_loss)
                prev_train_loss = train_loss

            if verbose:
                if torch.cuda.is_available():
                    mem_used = torch.cuda.memory_allocated() / (1024**2)  # Memory usage in MB
                    memory_usage_str = f", MEM: {mem_used:.2f} MB"
                else:
                    memory_usage_str = ""
                test_log = f", Test Loss: {test_loss:.4e}" if test_loss is not None else ""
                pprint(
                    0,
                    f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4e}{test_log}, "
                    f"LR: {current_lr:.2e}{memory_usage_str}",
                )
            if diverged:
                if verbose:
                    pprint(0, f"Stopping training at epoch {epoch + 1} due to a non-finite loss.")
                break
            if stop_early:
                if verbose:
                    pprint(0, f"Stopping training at epoch {epoch + 1}: the evaluation loss has not improved since epoch {best_epoch + 1}.")
                break

        results = {
            "train_loss": np.array(train_losses),
            "test_loss": np.array(test_losses),
            "lr": np.array(current_lr_vec),
            "loss_iterations_train": np.array(loss_iterations_train),
            "loss_iterations_test": np.array(loss_iterations_test),
            "grad_norms": np.array(grad_norms),
            "check": [True],
        }
        if best_model_file is not None and best_epoch is not None and verbose:
            pprint(0, f"Model of the best epoch ({best_epoch + 1}, evaluation loss {best_loss:.4e}) saved at {best_model_file}")
        if save_logs_path is not None:
            if save_logs_path.endswith(".npy"):
                fn = save_logs_path
            else:
                fn = os.path.join(save_logs_path, f"training_results_{self._model_name}.npy")
            os.makedirs(os.path.dirname(fn) or ".", exist_ok=True)
            if verbose:
                pprint(0, f"Printing losses on path {fn}")
            # Only a continued training extends the previous results; the file of any other run is overwritten
            if continuing and os.path.isfile(fn):
                results_old = np.load(fn, allow_pickle=True).item()
                for key in results.keys():
                    if key != 'check':
                        results[key] = np.concatenate((results_old.get(key, np.array([])), results[key]), axis=0)
                    else:
                        results[key] = list(results_old.get(key, [])) + results[key][:]
                if verbose:
                    pprint(0, "Updating previous data in file " + fn)
            np.save(fn, results)
            if verbose:
                pprint(0, f"Training results saved at {fn}")
        
        return results
            
    @cr("KAN.predict")
    def predict(
        self,
        X: torch.utils.data.Dataset,
        return_targets: bool = False,
        dataloader_kwargs: dict = {},
        **kwargs,
    ):
        r"""
        Predict the target values for the input data.

        The dataset is loaded into a DataLoader with the provided keyword arguments,
        the model is set to evaluation mode and the predictions are made using the input data.
        To make a prediction from a torch tensor, call the model directly.

        Args:
            X (torch.utils.data.Dataset): The dataset whose target values are to be predicted using the input data.
            return_targets (bool, optional): Whether to also return the true target values (default: ``False``).
            dataloader_kwargs (dict, optional): Additional keyword arguments to pass to the dataloader (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader. Overrides the following defaults: ``batch_size`` (the ``batch_size`` keyword argument, ``256`` if not given), ``num_workers=0``, ``pin_memory=PIN_MEMORY`` (``True`` if CUDA is available). ``shuffle`` and ``drop_last`` are always ``False``, so that the predictions keep the order and the size of the dataset.
            **kwargs: Only ``batch_size`` is used, as the default batch size of the dataloader.

        Returns:
            np.ndarray or tuple[np.ndarray, np.ndarray]: The predictions, and the true target values if ``return_targets`` is ``True``.
        """

        _dataloader_kwargs = {
            "batch_size": kwargs.get("batch_size", 256),
            "num_workers": 0,
            "pin_memory": PIN_MEMORY,
            **dataloader_kwargs,
            # The predictions must keep the order and the size of the dataset (Pipeline.evaluate passes the training dataloader_kwargs)
            "shuffle": False,
            "drop_last": False,
        }

        predict_dataloader = _create_dataloader(X, **_dataloader_kwargs)

        total_rows = len(predict_dataloader.dataset)
        num_columns = self.output_size
        all_predictions = np.empty((total_rows, num_columns))
        all_targets = np.empty((total_rows, num_columns)) if return_targets else None
        dtype = next(self.parameters()).dtype

        self.eval()
        start_idx = 0
        with torch.no_grad():
            for x, y in predict_dataloader:
                output = self(x.to(self.device, dtype, non_blocking=True))
                end_idx = start_idx + len(x)
                all_predictions[start_idx:end_idx, :] = output.cpu().numpy()
                if return_targets:
                    all_targets[start_idx:end_idx, :] = y.cpu().numpy()
                start_idx = end_idx

        if return_targets:
            return all_predictions, all_targets
        else:
            return all_predictions
        
    def _define_checkpoint(self):
        r"""
        Dictionary with the constructor arguments and the weights, saved by :meth:`save`.
        """
        checkpoint = {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "layer_type": _layer_type_name(self.layer_type) or self.layer_type,
            "model_name": self._model_name,
            "p_dropouts": self.p_dropouts,
            "degree": self.degree,
            "layer_kwargs": self.layer_kwargs,
            "input_domain": self.input_domain,
            "tanh_between_layers": self.tanh_between_layers,
            "init": self.init,
            "seed": self.seed,
            "state_dict": self.state_dict(),
        }

        return checkpoint
    
    def export(self,path:str,example_input:torch.Tensor=None,dynamic_batch:bool=True,aot:bool=True) -> str:
        r'''
        Export the model with ``torch.export`` for inference outside Python (e.g. C++), see :func:`pyLOM.NN.export`.

        Args:
            path (str): Path of the exported file, usually with the ``.pt2`` extension.
            example_input (torch.Tensor, optional): Example input; if ``None``, a random batch of 2 samples with ``input_size`` features (default: ``None``).
            dynamic_batch (bool, optional): If ``True``, the batch size may change at inference (default: ``True``).
            aot (bool, optional): If ``True``, compile an AOTInductor package for C++; otherwise save the ExportedProgram (default: ``True``).

        Returns:
            str: The path of the exported file.
        '''
        if example_input is None:
            example_input = _random_input(self,(2,self.input_size))
        return export(self,path,example_input,dynamic_batch,aot)

    def save(self, path: str, save_only_model: bool = False):
        r"""
        Save the model to a checkpoint file.

        Args:
            path (str): Path to save the model. It can be either a path to a directory or a file name. If it is a directory, the model is saved as ``<model_name>.pth`` in it.
            save_only_model (bool, optional): Whether to only save the model, or also the optimizer and scheduler, if the model has them (after ``fit``, or loaded from a checkpoint). When ``True``, training cannot be resumed from the checkpoint (default: ``False``).
        """
        checkpoint = self._define_checkpoint()

        if not save_only_model:
            # The optimizer and scheduler only exist once fit has run
            if hasattr(self, "optimizer"):
                checkpoint["optimizer"] = self.optimizer.state_dict()
                checkpoint["scheduler"] = self.scheduler.state_dict() if self.scheduler is not None else None
            else:
                # A loaded model keeps the states of its checkpoint until it is trained
                checkpoint["optimizer"] = getattr(self, "optimizer_state_dict", None)
                checkpoint["scheduler"] = getattr(self, "scheduler_state_dict", None)

        if os.path.isdir(path):
            path = os.path.join(path, f"{self._model_name}.pth")

        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: str, device: torch.device = torch.device("cpu")):
        r"""
        Loads a model from a checkpoint file. The model is returned in evaluation mode. If the checkpoint contains the optimizer and scheduler states,
        they are restored by the next call to ``fit``, which resumes the training.

        Args:
            path (str): Path to the checkpoint file.
            device (torch.device, optional): Device where the model is loaded (default: ``torch.device('cpu')``).

        Returns:
            KAN: The loaded KAN model with the trained weights.
        """

        pprint(0, "Loading model...")
        try:
            checkpoint = torch.load(path, map_location=device, weights_only=True)
        except pickle.UnpicklingError:
            # Checkpoints with Python objects, such as the layer class stored by previous versions
            checkpoint = torch.load(path, map_location=device, weights_only=False, pickle_module=_checkpoint_pickle)
            raiseWarning("The model has been loaded with weights_only set to False. According with torch documentation, this is not recommended if you do not trust the source of your saved model, as it could lead to arbitrary code execution.")
        state_dict = checkpoint.pop("state_dict")
        # The optimizer and scheduler are missing when saved with save_only_model or before fit
        optimizer_state = checkpoint.pop("optimizer", None)
        scheduler_state = checkpoint.pop("scheduler", None)
        # Passing the seed to the constructor would reseed the global random generators
        seed = checkpoint.pop("seed", None)
        model = cls(device=device, **checkpoint)
        model.seed = seed

        if optimizer_state is not None:
            model.optimizer_state_dict = optimizer_state
        if scheduler_state is not None:
            model.scheduler_state_dict = scheduler_state
        model.load_state_dict(state_dict)
        model.eval()
        pprint(0, f"Loaded KAN model: {checkpoint['model_name']}")
        keys_print = [
            "input_size",
            "output_size",
            "n_layers",
            "hidden_size",
            "layer_type",
            "p_dropouts",
            "degree"
        ]
        for key in keys_print:
            pprint(0, f"{key}: {checkpoint.get(key)}")

        return model

    @classmethod
    @cr("KAN.create_optimized_model")
    def create_optimized_model(
        cls, 
        train_dataset: torch.utils.data.Dataset, 
        eval_dataset: torch.utils.data.Dataset, 
        optuna_optimizer: OptunaOptimizer,
        **kwargs,
    ) -> Tuple[nn.Module, Dict]:
        r"""
        Create an optimized KAN model using Optuna. The model is trained on the training dataset and the metric to optimize is the loss on the evaluation dataset at the last epoch
        or, if ``save_best`` is ``True``, the lowest one of the training: the one of the model that ``save_best`` keeps. ``early_stopping_patience`` is applied as in ``fit``.
        The search space is sampled with ``pyLOM.NN.utils.suggest_params``: a pair of numbers ``(low, high)`` is a range, any other tuple or list is a list of choices
        (e.g. layer classes), a dictionary with a ``"type"`` key is an explicit specification (``"int"``, ``"float"``, ``"categorical"``, ``"pow2"``, ``"towards_one"``, ``"batch_scaled"``),
        any other dictionary is searched recursively, and any other value is fixed. ``input_domain`` is always a fixed value, since it is a ``(low, high)`` pair.

        Trials whose loss is not finite, or that run out of memory, are pruned. With ``save_best``, a trial that diverges keeps the loss of its best epoch, and is only pruned
        if no evaluation loss is finite. The number of epochs trained is stored in the user attribute ``epochs_trained`` of each trial. The parameters of any trial of the study
        can be recovered with ``trial_params``.

        If ``optuna_optimizer`` has ``seeds``, each trial trains one model per seed, and its value is the mean over the seeds of the metric of each model
        (see ``pyLOM.NN.optimizer.run_trial``).

        Args:
            train_dataset (torch.utils.data.Dataset): The training dataset.
            eval_dataset (torch.utils.data.Dataset, optional): The evaluation dataset (default: ``None``).
            optuna_optimizer (OptunaOptimizer): The optimizer to use for optimization.
            **kwargs: Additional keyword arguments.

        Returns:
            Tuple [KAN, Dict]: The optimized model and the optimization parameters.

        Example:
            >>> from pyLOM.NN import KAN, OptunaOptimizer
            >>> # Split the dataset
            >>> train_dataset, eval_dataset = dataset.get_splits([0.8, 0.2])
            >>>
            >>> # Define the optimization parameters
            >>> optimization_params = {
            >>>     "lr": (0.00001, 0.1),
            >>>     "batch_size": (10, 64),
            >>>     "hidden_size": (10, 40), # optimizable parameter
            >>>     "n_layers": (1, 4),
            >>>     "print_eval_rate": 2,
            >>>     "epochs": 10, # non-optimizable parameter
            >>>     "scheduler_class": torch.optim.lr_scheduler.StepLR,
            >>>     "scheduler_kwargs": {
            >>>         "gamma": (0.95, 0.99),
            >>>         "step_size": 1
            >>>     },
            >>>     "model_name": "kan_test_optuna",
            >>>     'device': device,
            >>>     "layer_type": (pyLOM.NN.ChebyshevLayer, pyLOM.NN.JacobiLayer),
            >>>     "degree": (3, 10),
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
            >>> model, optimization_params = KAN.create_optimized_model(train_dataset, eval_dataset, optimizer)
            >>>
            >>> # Fit the model
            >>> model.fit(train_dataset, eval_dataset, **optimization_params)
        """
        optimization_params = optuna_optimizer.optimization_params
        input_dim, output_dim = train_dataset[0][0].shape[0], train_dataset[0][1].shape[0]
        if eval_dataset is None:
            raiseError("create_optimized_model needs an eval_dataset to compute the metric to optimize")
        default_epochs = inspect.signature(cls.fit).parameters["epochs"].default

        def build_model(params):
            return cls(input_size=input_dim, output_size=output_dim, **params)

        def optimization_function(trial) -> float:
            training_params = suggest_params(optimization_params, trial, fixed=_FIXED_PARAMS)
            return run_trial(trial, optuna_optimizer, build_model, training_params, train_dataset, eval_dataset, default_epochs)

        best_params = optuna_optimizer.optimize(objective_function=optimization_function)
        # The values of the parameters sampled through another one (e.g. pow2, through its exponent)
        best_params = cls.trial_params(optimization_params, _flatten_params(best_params))

        # Update params with best ones
        OptunaOptimizer.apply_to(optimization_params, optimized_params=best_params)

        return cls(input_size=input_dim, output_size=output_dim, **optimization_params), optimization_params

    @staticmethod
    def trial_params(optimization_params: Dict, params: Dict) -> Dict:
        r"""
        Parameters of the model and of its training in a trial of ``create_optimized_model``: the search space with the values that
        Optuna sampled in that trial. Useful to train again any trial of a study, not only the best one.

        Args:
            optimization_params (Dict): The search space given to ``create_optimized_model``.
            params (Dict): The parameters of the trial as stored by Optuna, e.g. ``study.trials[i].params``.

        Returns:
            Dict: The parameters, to build the model and to train it.

        Example:
            >>> study = optuna.load_study(study_name="optuna_study", storage="sqlite:///optuna_studies.db")
            >>> params = KAN.trial_params(optimization_params, study.best_trial.params)
            >>> model = KAN(input_size, output_size, **params)
            >>> model.fit(train_dataset, eval_dataset, **params)
        """
        return _trial_params(optimization_params, params, fixed=_FIXED_PARAMS)


class KAN_SIN(KAN):
    r"""
    KAN model with a sine layer at the beginning: the inputs go through a sine layer of ``nneuron_sin`` neurons, whose outputs feed the KAN.

    Args:
        *args: Positional arguments of :class:`KAN`.
        nneuron_sin (int): Number of neurons of the sine layer.
        sigma (float, optional): Standard deviation of the initial weights of the sine layer (default: ``1.0``).
        **kwargs: Keyword arguments of :class:`KAN`. ``input_domain`` is not used, since the inputs of the KAN are the sine features.
    """

    def __init__(
        self,
        *args,
        nneuron_sin: int,
        sigma: float = 1.0,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.nneuron_sin = nneuron_sin
        self.sigma = sigma

        # Sine layer in front of the KAN; the input layer of the KAN now takes its outputs, already in [-1, 1] (no domain mapping)
        self.sine  = SineLayer(self.input_size, self.nneuron_sin, self.sigma)
        self.input = self._create_layer(self.nneuron_sin, self.hidden_size)
        self.to(self.device)

        if kwargs.get("verbose", True):
            pprint(0, "Adding sin layer at the beginning:")
            for key in ["nneuron_sin", "sigma"]:
                pprint(0, f"\t{key}: {getattr(self, key)}")
            pprint(0,
                f"\ttotal_size (trained params):\t{sum(p.numel() for p in self.parameters() if p.requires_grad)}"
            )

    def forward(self, x):
        r"""
        Do a forward evaluation of the data: the sine layer followed by the KAN.

        Args:
            x (torch.Tensor): Input data to the neural network.

        Returns:
            torch.Tensor: Prediction of the neural network.
        """
        return super().forward(self.sine(x))

    def _define_checkpoint(self):
        r"""
        Checkpoint of :class:`KAN` plus the arguments of the sine layer.
        """
        checkpoint = super()._define_checkpoint()
        checkpoint["sigma"] = self.sigma
        checkpoint["nneuron_sin"] = self.nneuron_sin

        return checkpoint


def _as_domain(domain):
    if domain is None:
        return None
    low, high = (float(value) for value in domain)
    if not low < high:
        raiseError(f"The domain must be (low, high) with low < high, got {domain}")
    return (low, high)


def _layer_input(x, input_dim, domain, tanh):
    r"""
    Input of a polynomial layer as a (batch_size, input_dim) tensor, mapping ``domain`` onto [-1, 1] and bounding it
    with ``tanh`` when requested.
    """
    if x.ndim > 1 and x.shape[-1] != input_dim:
        raiseError(f"The layer expects {input_dim} input features, got a tensor of shape {tuple(x.shape)}")
    x = torch.reshape(x, (-1, input_dim))  # shape = (batch_size, inputdim)
    if domain is not None:
        low, high = domain
        x = x * (2 / (high - low)) - (high + low) / (high - low)
    if tanh:
        x = torch.tanh(x)
    return x


def _init_coefficients(coeffs, init, slope=1.0):
    r"""
    Initialize the coefficients, of shape (input_dim, output_dim, degree + 1), of a polynomial layer.

    - ``"default"``: all of them from N(0, (1/(input_dim (degree + 1)))^2).
    - ``"linear"``: the layer starts close to a random linear map. The degree-1 coefficients are drawn from
      N(0, 1/(slope^2 input_dim)), where ``slope`` is the derivative of the degree-1 polynomial, the constant terms are
      zero and the higher degrees are drawn from N(0, _LINEAR_INIT_HIGH_STD^2/input_dim).
    """
    if init not in _INITS:
        raiseError(f"Unknown init '{init}', available options are: {', '.join(_INITS)}")
    input_dim, _, n_basis = coeffs.shape
    if init == "default":
        nn.init.normal_(coeffs, mean=0.0, std=1 / (input_dim * n_basis))
        return
    with torch.no_grad():
        nn.init.normal_(coeffs, mean=0.0, std=_LINEAR_INIT_HIGH_STD / math.sqrt(input_dim))
        coeffs[:, :, 0] = 0.0
        if n_basis > 1:
            nn.init.normal_(coeffs[:, :, 1], mean=0.0, std=1 / (slope * math.sqrt(input_dim)))


class ChebyshevLayer(nn.Module):
    """
    Chebyshev layer for KAN model. Each output is ``y_o = sum_i sum_k c_{i,o,k} T_k(x_i)``, with the Chebyshev polynomials ``T_k`` up to the given degree.

    Args:
        input_dim (int): The number of input features.
        output_dim (int): The number of output features.
        degree (int): The degree of the Chebyshev polynomial.
        domain (Tuple[float, float], optional): Range of the inputs, which is mapped onto [-1, 1], where the polynomials are defined. If ``None``, the inputs are used as they are (default: ``None``).
        tanh (bool, optional): Whether to apply ``tanh`` to the inputs, after the ``domain`` mapping, to keep them in [-1, 1] (default: ``False``).
        init (str, optional): Initialization of the coefficients, ``"default"`` or ``"linear"`` (see ``KAN``) (default: ``"default"``).
        **kwargs: Not used.
    """

    def __init__(self, input_dim, output_dim, degree, domain=None, tanh=False, init="default", **kwargs):
        super().__init__()
        self.inputdim = input_dim
        self.outdim = output_dim
        self.degree = degree
        self.domain = _as_domain(domain)
        self.tanh = tanh

        self.cheby_coeffs = nn.Parameter(torch.empty(input_dim, output_dim, degree + 1))
        _init_coefficients(self.cheby_coeffs, init)

    def forward(self, x):
        r"""
        Evaluate the Chebyshev layer.

        Args:
            x (torch.Tensor): Input, reshaped to (batch_size, input_dim), with ``domain`` mapped onto [-1, 1] and ``tanh`` applied if set.

        Returns:
            torch.Tensor: Output, shape (batch_size, output_dim).
        """
        x = _layer_input(x, self.inputdim, self.domain, self.tanh)
        # Chebyshev polynomials: T_0 = 1, T_1 = x, T_k = 2x T_{k-1} - T_{k-2}
        cheby = [torch.ones_like(x), x][: self.degree + 1]
        if self.degree > 1:
            two_x = 2 * x
        for _ in range(2, self.degree + 1):
            cheby.append(two_x * cheby[-1] - cheby[-2])
        cheby = torch.stack(cheby, dim=-1)  # shape = (batch_size, inputdim, degree + 1)
        # Compute the Chebyshev interpolation
        y = torch.einsum(
            "bid,iod->bo", cheby, self.cheby_coeffs
        )  # shape = (batch_size, outdim)
        return y


class JacobiLayer(nn.Module):
    """
    Jacobi layer for KAN model.

    Args:
        input_dim (int): The number of input features.
        output_dim (int): The number of output features.
        degree (int): The degree of the Jacobi polynomial.
        a (float, optional): The first parameter of the Jacobi polynomial, greater than -1 (default: ``1.0``).
        b (float, optional): The second parameter of the Jacobi polynomial, greater than -1 (default: ``1.0``).
        domain (Tuple[float, float], optional): Range of the inputs, which is mapped onto [-1, 1], where the polynomials are defined. If ``None``, the inputs are used as they are (default: ``None``).
        tanh (bool, optional): Whether to apply ``tanh`` to the inputs, after the ``domain`` mapping, to keep them in [-1, 1] (default: ``False``).
        init (str, optional): Initialization of the coefficients, ``"default"`` or ``"linear"`` (see ``KAN``) (default: ``"default"``).
    """

    def __init__(self, input_dim, output_dim, degree, a=1.0, b=1.0, domain=None, tanh=False, init="default"):
        super().__init__()
        if a <= -1 or b <= -1:
            raiseError(f"The parameters of the Jacobi polynomials must be greater than -1, got a={a} and b={b}")
        self.inputdim = input_dim
        self.outdim = output_dim
        self.a = a
        self.b = b
        self.degree = degree
        self.domain = _as_domain(domain)
        self.tanh = tanh

        self.jacobi_coeffs = nn.Parameter(
            torch.empty(input_dim, output_dim, degree + 1)
        )
        # The degree-1 polynomial is ((a - b) + (a + b + 2) x) / 2
        _init_coefficients(self.jacobi_coeffs, init, slope=(a + b + 2) / 2)

    def forward(self, x):
        r"""
        Evaluate the Jacobi layer.

        Args:
            x (torch.Tensor): Input, reshaped to (batch_size, input_dim), with ``domain`` mapped onto [-1, 1] and ``tanh`` applied if set.

        Returns:
            torch.Tensor: Output, shape (batch_size, output_dim).
        """
        x = _layer_input(x, self.inputdim, self.domain, self.tanh)
        # Jacobi polynomials by their three-term recurrence
        jacobi = [torch.ones_like(x)]
        if self.degree > 0:
            jacobi.append(((self.a - self.b) + (self.a + self.b + 2) * x) / 2)
        for i in range(2, self.degree + 1):
            theta_k = (
                (2 * i + self.a + self.b)
                * (2 * i + self.a + self.b - 1)
                / (2 * i * (i + self.a + self.b))
            )
            theta_k1 = (
                (2 * i + self.a + self.b - 1)
                * (self.a * self.a - self.b * self.b)
                / (2 * i * (i + self.a + self.b) * (2 * i + self.a + self.b - 2))
            )
            theta_k2 = (
                (i + self.a - 1)
                * (i + self.b - 1)
                * (2 * i + self.a + self.b)
                / (i * (i + self.a + self.b) * (2 * i + self.a + self.b - 2))
            )
            jacobi.append((theta_k * x + theta_k1) * jacobi[i - 1] - theta_k2 * jacobi[i - 2])
        jacobi = torch.stack(jacobi, dim=-1)  # shape = (batch_size, inputdim, degree + 1)
        # Compute the Jacobian interpolation
        y = torch.einsum(
            "bid,iod->bo", jacobi, self.jacobi_coeffs
        )  # shape = (batch_size, outdim)
        return y

class SineLayer(nn.Module):
    """
    Sine layer for KAN model.
    Args:
        input_size (int): The number of input features.
        output_size (int): The number of output features.
        sigma (float, optional): The standard deviation of the weights (default: ``1.0``).
    """

    def __init__(self, input_size, output_size, sigma=1.0):
        super(SineLayer, self).__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.sigma = sigma
        self.init_weights()
 
    def init_weights(self):
        r"""
        Initialize the weights with a normal distribution of standard deviation ``sigma`` and the biases with zeros.
        """
        nn.init.normal_(self.linear.weight, mean=0.0, std=self.sigma)
        nn.init.zeros_(self.linear.bias)
 
    def forward(self, x):
        r"""
        Evaluate the sine layer, ``sin(W x + b)``.

        Args:
            x (torch.Tensor): Input, shape (batch_size, input_size).

        Returns:
            torch.Tensor: Output, shape (batch_size, output_size).
        """
        return torch.sin( self.linear(x))

# Layers that KAN accepts by name and stores by name in its checkpoints
_LAYER_TYPES = {"ChebyshevLayer": ChebyshevLayer, "JacobiLayer": JacobiLayer}


def _layer_type_name(layer_type):
    name = getattr(layer_type, "__name__", None)
    return name if _LAYER_TYPES.get(name) is layer_type else None
