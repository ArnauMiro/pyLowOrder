#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# MLP (Multilayer Perceptron) class.
#
# Last rev: 17/12/2026
#
# Precision: a Dataset keeps the precision it was given, and the data is converted to
# the model's own dtype when it enters the model. The model's dtype is the dtype of its
# weights, next(self.parameters()).dtype: float32 by default, float64 if the model is
# converted after building (.double() or .to(torch.float64)) or built after
# torch.set_default_dtype(torch.float64).

import os, math, inspect, numpy as np, torch, torch.nn as nn

from typing                 import Dict, List, Tuple, Callable
from torch.nn.parallel      import DistributedDataParallel

from ..                     import get_device, PIN_MEMORY, set_seed
from ..optimizer            import OptunaOptimizer, run_trial
from ..dataset              import _create_dataloader, _EVAL_BATCH_SIZE
from ..utils                import suggest_params
from ..utils.optuna_utils   import trial_params as _trial_params, _flatten_params
from ..loss                 import BaseLossFunction, TorchLossAdapter
from ..utils.callbacks      import EarlyStopper
from ..utils.deploy         import export, _random_input
from ..utils.distributed    import init_distributed, is_main_process, sum_over_ranks, distributed_train_sampler, distributed_eval_sampler
from ...                    import pprint, cr
from ...utils.errors        import raiseWarning, raiseError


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
        device (torch.device, optional): Device to use (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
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
        device: torch.device = None,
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
        self.device = get_device(device)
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
        r"""
        Number of trainable parameters.
        """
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
        early_stopping_patience: int = None,
        ddp: bool = False,
        **kwargs,
    )-> Dict[str, List[float]]:
        r"""
        Fit the model to the training data. If eval_set is provided, the model will be evaluated on this set after each epoch. Calling ``fit`` again continues the training with the same optimizer and scheduler.

        With ``ddp=True`` the training is distributed over all the MPI processes, one GPU each, with ``torch.nn.parallel.DistributedDataParallel`` (data parallelism):
            
            - Launch the script as any parallel pyLOM script, with one process per GPU (e.g. ``srun python script.py`` with ``--ntasks-per-node=4 --gres=gpu:4``). Every process runs the whole script: it builds the same model and calls ``fit`` with the same arguments and the whole datasets. Note that ``pyLOM.Dataset.load`` of an HDF5 file gives each MPI process only a part of the points: gather them with ``pyLOM.utils.mpi_gather(...,all=True)`` before building the ``pyLOM.NN.Dataset`` (see ``Examples/NN/example_MLP_DDP_DLR_airfoil.py``).
            - In each epoch, every process trains on a different part of the training set (1/N of it with N processes), reshuffled every epoch (a ``sampler`` in ``dataloader_kwargs`` is not used). After each batch the gradients are averaged over the processes, so all of them keep the same model.
            - ``batch_size`` is the batch size **per process**: each optimizer step uses ``batch_size * N`` samples (the effective batch size), and an epoch has N times fewer steps than with a single process. The learning rate is not rescaled: to reproduce a single-process training with batch size B, use ``batch_size=B // N``; larger effective batches usually need a larger learning rate.
            - The loss and its gradient are those of the effective batch, also for the loss functions of pyLOM that use statistics of the batch (e.g. the normalization of the weights of ``GradientWeightedMSE``) or sums over it, which are reduced over all the processes. Custom loss functions must follow the rules of ``BaseLossFunction`` for this.
            - The evaluation set is split among the processes too, and ``test_loss`` is the loss over the whole set. ``save_best`` and ``early_stopping_patience`` use it, so all the processes stop at the same epoch.
            - Only rank 0 prints and writes files (``save_logs_path``, ``save_best``). Optimizers that evaluate the closure several times per step, such as LBFGS, are not supported.
        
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
            save_logs_path (str, optional): Path to save the training results, either a ``.npy`` file or a directory, where they are saved as ``training_results_<model_name>.npy``. If ``None``, no results will be saved (default: ``None``). The file is overwritten, unless the call continues a previous training, whose losses are then extended and whose epochs are numbered after the saved ones. The returned results are those of this call.
            print_rate_batch (int, optional): Print loss every ``print_rate_batch`` batches (default: ``0``). If set to ``0``, no print will be done.
            print_rate_epoch (int, optional): Print loss every ``print_rate_epoch`` epochs (default: ``1``). If set to ``0``, no print will be done.
            save_best (bool, optional): Whether to save the model of the epoch with the lowest evaluation loss of this call to ``fit``, as ``best_model_<model_name>.pth`` in the folder of ``save_logs_path`` (the folder itself, or the one of the ``.npy`` file). The file is written each time the evaluation loss improves, with the optimizer and scheduler states of that epoch. The model in memory is the one of the last epoch (default: ``False``).
            early_stopping_patience (int, optional): Stop the training when the evaluation loss has not improved for this number of epochs, with ``pyLOM.NN.EarlyStopper(patience=early_stopping_patience)`` (an epoch whose evaluation loss equals the best one exactly only counts if the training loss increased). ``None`` disables it (default: ``None``).
            ddp (bool, optional): If ``True``, distribute the training over the MPI processes with ``DistributedDataParallel``, as explained above (default: ``False``).
            **kwargs: Not used.

            The model is evaluated on ``eval_dataset`` every epoch, in batches of at least ``8192`` samples and without shuffling; the evaluation loss is the mean squared error over all its samples.
            The training stops at the end of the first epoch whose training or evaluation loss is not finite. ``save_best`` and ``early_stopping_patience`` need ``eval_dataset``, and
            ``save_best`` also needs ``save_logs_path``: without them, they are ignored with a warning.

        Returns:
            Dict[str, List[float]]: Dictionary containing the training and evaluation results:

                - "train_loss": List of training losses for each epoch.
                - "test_loss": List of evaluation losses for each epoch (if eval_dataset is provided).
                - "lr": List of learning rates for each epoch.
                - "loss_iterations_train": List of training losses for each iteration. With ``ddp=True``, the loss of the effective batch (mean over the processes).
                - "loss_iterations_test": List of evaluation losses for each iteration (if eval_dataset is provided). With ``ddp=True``, those of the batches of this process (they may differ between processes).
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

        # With ddp, NCCL for a model on the GPU and Gloo for a model on the CPU
        device = next(self.parameters()).device
        world_size = init_distributed("nccl" if device.type == "cuda" else "gloo")[1] if ddp else 1

        # The loaders are built on every call, so that a continued training uses the datasets and batch size it is given.
        # With ddp, each process loads its part of the datasets
        train_sampler = distributed_train_sampler(train_dataset, _dataloader_kwargs["shuffle"]) if ddp else _dataloader_kwargs.get("sampler")
        self.train_dataloader = _create_dataloader(train_dataset, **{**_dataloader_kwargs, "sampler": train_sampler})
        if eval_dataset is not None:
            # The evaluation does not depend on the training batch size nor on the order (or sampler) of the training samples
            eval_sampler = distributed_eval_sampler(eval_dataset) if ddp else None
            self.eval_dataloader = _create_dataloader(
                eval_dataset,
                **{**_dataloader_kwargs, "sampler": eval_sampler, "batch_size": max(_dataloader_kwargs["batch_size"], _EVAL_BATCH_SIZE), "shuffle": False, "drop_last": False},
            )

        # save_best and early stopping compare evaluation losses: without an eval_dataset they are switched off
        if eval_dataset is None and (save_best or early_stopping_patience is not None):
            raiseWarning("<save_best> and <early_stopping_patience> need an <eval_dataset>: they are ignored")
            save_best, early_stopping_patience = False, None
        best_model_file = None
        if save_best:
            if save_logs_path is None:
                raiseWarning("<save_best> needs a <save_logs_path>: the model of the best epoch is not saved")
            else:
                best_model_dir = os.path.dirname(save_logs_path) if save_logs_path.endswith(".npy") else save_logs_path
                best_model_file = os.path.join(best_model_dir, f"best_model_{self._model_name}.pth")
                os.makedirs(best_model_dir or ".", exist_ok=True)

        # Training continues when the optimizer state comes from a previous call or from a loaded checkpoint
        continuing = hasattr(self, "optimizer") or hasattr(self, "optimizer_state_dict")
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
        
        # States of a loaded checkpoint: they are restored once, by the first fit after load, which resumes the training
        if hasattr(self, "optimizer_state_dict"):
            self.optimizer.load_state_dict(self.optimizer_state_dict)
            del self.optimizer_state_dict
            restored_lr = self.optimizer.param_groups[0]["lr"]
            # The loaded state carries its own learning rate, which wins over lr
            if restored_lr != lr:
                raiseWarning(f"Training resumes from the loaded optimizer state, with learning rate <{restored_lr:.3e}> instead of <lr={lr:.3e}>")

        # A loaded scheduler state needs a scheduler to go into
        if hasattr(self, "scheduler_state_dict"):
            if self.scheduler is not None:
                self.scheduler.load_state_dict(self.scheduler_state_dict)
            else:
                raiseWarning("The loaded scheduler state is discarded because no <scheduler_class> was given")
            del self.scheduler_state_dict

        train_losses = []
        test_losses = []
        loss_iterations_train = []
        loss_iterations_test = []
        current_lr_vec = []
        grad_norms = []

        # A continued training extends the saved losses: its epochs are numbered after the saved ones
        results_fn = None
        if save_logs_path is not None:
            results_fn = save_logs_path if save_logs_path.endswith(".npy") else os.path.join(save_logs_path, f"training_results_{self._model_name}.npy")
        results_old = np.load(results_fn, allow_pickle=True).item() if continuing and results_fn is not None and os.path.isfile(results_fn) else None
        epochs_done = len(results_old["train_loss"]) if results_old is not None else 0
        total_epochs = epochs_done + epochs
        self.mname = f"{self._model_name}_{total_epochs:05d}"

        if isinstance(loss_fn, BaseLossFunction):
            pass
        elif isinstance(loss_fn, torch.nn.Module):
            loss_fn = TorchLossAdapter(loss_fn)
        elif callable(loss_fn) and issubclass(loss_fn, BaseLossFunction):
            loss_fn = loss_fn(**loss_fn_kwargs)
        else:
            raiseError("loss_fn must be either a BaseLossFunction, a torch.nn.Module, or a BaseLossFunction callable class")

        # With ddp, the training forward passes go through the DDP wrapper, whose backward averages the gradients over the processes
        model = self
        if ddp:
            # Each process would stop its line search at a different evaluation, and wait for the others forever
            if isinstance(self.optimizer, torch.optim.LBFGS):
                raiseError("<ddp=True> does not support optimizers that evaluate the closure several times per step, such as LBFGS")
            model = DistributedDataParallel(self, device_ids=[device] if device.type == "cuda" else None)

        def compute_loss(batch, mode="train"):
            batch = self.unpack_batch(batch)
            if mode == "train":
                return loss_fn(model, batch)
            elif mode == "eval":
                preds = self(batch["x"])
                return torch.nn.functional.mse_loss(preds, batch["y"])
            else:
                raiseError(f"Unknown mode: {mode}")

        # Batches keep the dataset precision, the model works in its own dtype
        dtype = next(self.parameters()).dtype
        # Best evaluation loss of this call to fit (epochs numbered from 1), for save_best and the messages
        best_loss, best_epoch = math.inf, None
        stopper = EarlyStopper(patience=early_stopping_patience) if early_stopping_patience is not None else None
        prev_train_loss = math.inf

        for epoch in range(1+epochs_done, 1+total_epochs):
            model.train()
            if hasattr(self.train_dataloader.dataset, "train"):
                self.train_dataloader.dataset.train()
            if ddp:
                train_sampler.set_epoch(epoch)

            # The losses and gradient norms of the steps stay on the device during the epoch: one synchronization per epoch
            closure_losses, step_losses, step_norms = [], [], []

            def closure():
                r"""
                Forward and backward pass of the current batch, for ``optimizer.step``.
                """
                self.optimizer.zero_grad()
                loss_val = compute_loss(batch, mode="train")
                loss_val.backward()
                closure_losses.append(loss_val.detach())
                return loss_val

            for b_idx, batch in enumerate(self.train_dataloader):
                batch = tuple(b.to(self.device, dtype=dtype) for b in batch)
                batch_loss = self.optimizer.step(closure)
                step_losses.append(batch_loss.detach())
                step_norms.append(torch.norm(torch.stack([p.grad.norm() for p in self.parameters() if p.grad is not None])))

                if print_rate_batch != 0 and (b_idx % print_rate_batch) == 0:
                    pprint(
                        0,
                        f"\tBatch {b_idx+1}/{len(self.train_dataloader)}, Train Loss: {float(batch_loss):.4e}",
                        flush=True
                    )

            # The losses of every evaluation of the closure (several per step with optimizers such as LBFGS) and of each step
            n_iterations = b_idx + 1
            losses = torch.stack(closure_losses).double().cpu().tolist()
            grad_norms.extend(torch.stack(step_norms).double().cpu().tolist())
            if ddp:
                # The loss of each step is that of the effective batch: the mean over the processes
                losses = [loss / world_size for loss in sum_over_ranks(losses, self.device)]
                train_loss = sum(losses) / n_iterations
            else:
                train_loss = sum(torch.stack(step_losses).double().cpu().tolist()) / n_iterations
            loss_iterations_train.extend(losses)
            train_losses.append(train_loss)

            if self.scheduler is not None:
                self.scheduler.step()

            diverged = not math.isfinite(train_loss)

            test_loss = 0.0
            if eval_dataset is not None:
                self.eval()
                if hasattr(self.eval_dataloader.dataset, "eval"):
                    self.eval_dataloader.dataset.eval()
                eval_losses, eval_sizes = [], []
                with torch.no_grad():
                    for sample in self.eval_dataloader:
                        sample = tuple(s.to(self.device, dtype=dtype) for s in sample)
                        eval_losses.append(compute_loss(sample, mode="eval").detach())
                        eval_sizes.append(len(sample[0]))
                # One synchronization per evaluation; the loss is the mean over all the samples (of all the processes, with ddp)
                eval_losses = torch.stack(eval_losses).double().cpu().numpy()
                loss_iterations_test.extend(eval_losses.tolist())
                if ddp:
                    test_loss_sum, n_test = sum_over_ranks([float(np.dot(eval_losses, eval_sizes)), sum(eval_sizes)], self.device)
                    test_loss = test_loss_sum / n_test
                else:
                    test_loss = float(np.average(eval_losses, weights=eval_sizes))
                test_losses.append(test_loss)
                diverged = diverged or not math.isfinite(test_loss)

            # Saved after the scheduler step, so that a training resumed from this file continues with the next epoch
            # (with ddp, only rank 0 writes it; the losses, and so the decisions, are the same in all the processes)
            if eval_dataset is not None and test_loss < best_loss:
                best_loss, best_epoch = test_loss, epoch
                if best_model_file is not None:
                    self.save(best_model_file)
            stop_early = stopper is not None and stopper.early_stop(test_loss, prev_train_loss, train_loss)
            prev_train_loss = train_loss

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

            if diverged:
                pprint(0, f"Stopping training at epoch {epoch}/{total_epochs} due to a non-finite loss.", flush=True)
                break
            if stop_early:
                pprint(0, f"Stopping training at epoch {epoch}/{total_epochs}: the evaluation loss has not improved since epoch {best_epoch}.", flush=True)
                break

        if best_model_file is not None and best_epoch is not None and print_rate_epoch != 0:
            pprint(0, f"Model of the best epoch ({best_epoch}, evaluation loss {best_loss:.4e}) saved at {best_model_file}")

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

        if results_fn is not None and is_main_process():
            pprint(0, f"\nPrinting losses on path: {results_fn}")
            os.makedirs(os.path.dirname(results_fn) or ".", exist_ok=True)
            # Only a continued training extends the previous results; the file of any other run is overwritten
            saved = results
            if results_old is not None:
                saved = {key: (list(results_old.get(key, [])) + value if key == "check" else np.concatenate((results_old.get(key, np.array([])), value), axis=0))
                         for key, value in results.items()}
            np.save(results_fn, saved)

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

        predict_dataloader = _create_dataloader(X, **_dataloader_kwargs)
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
        r"""
        Dictionary with the constructor arguments and the weights, saved by :meth:`save`.
        """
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

    def save(
        self, 
        path: str,
        save_only_model: bool = False
    ):
        r"""
        Save the model to a checkpoint file.

        Args:
            path (str): Path to save the model. It can be either a path to a directory or a file name. If it is a directory, the model is saved in it as ``<model_name>_<epochs>.pth`` after fit and as ``<model_name>.pth`` before.
            save_only_model (bool, optional): If ``True``, only the model state will be saved. If ``False``, the optimizer and scheduler states will also be saved, if the model has them (after ``fit``, or loaded from a checkpoint) (default: ``False``).

            In distributed training, only rank 0 writes the file.
        """
        # In distributed training all the processes hold the same model: rank 0 writes it and the others return
        if not is_main_process():
            return

        checkpoint = self._define_checkpoint()

        if not save_only_model:
            # The optimizer and scheduler only exist once fit has run
            if hasattr(self, "optimizer"):
                checkpoint["optimizer"] = self.optimizer.state_dict()
                if self.scheduler is not None:
                    checkpoint["scheduler"] = self.scheduler.state_dict()
            else:
                # A loaded model keeps the states of its checkpoint until it is trained
                if hasattr(self, "optimizer_state_dict"):
                    checkpoint["optimizer"] = self.optimizer_state_dict
                if hasattr(self, "scheduler_state_dict"):
                    checkpoint["scheduler"] = self.scheduler_state_dict
        
        if os.path.isdir(path):
            # mname (with the number of epochs) is only set by fit
            path = os.path.join(path, f"{getattr(self, 'mname', self._model_name)}.pth")
        torch.save(checkpoint, path)

    @classmethod
    def load(
        cls, 
        path: str,
        device: torch.device = None,
        verbose: bool = True,
    ):
        r"""
        Load the model from a checkpoint file. Does not require the model to be instantiated. If the checkpoint contains the optimizer and scheduler states,
        they are restored by the next call to ``fit``, which resumes the training.

        Args:
            path (str): Path to the file to load the model from.
            device (torch.device, optional): Device to use (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
            verbose (bool, optional): If ``True``, prints the model parameters and total size after loading (default: ``True``).

        Returns:
            MLP: The loaded model with the trained weights.
        """
        device     = get_device(device)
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
            # Passing the seed to the constructor would reseed the global random generators
            None,
            checkpoint["model_name"],
            verbose=verbose,
        )
        model.seed = checkpoint["seed"]

        model.load_state_dict(checkpoint["state_dict"])
        if checkpoint.get("optimizer") is not None:
            model.optimizer_state_dict = checkpoint["optimizer"]
        if checkpoint.get("scheduler") is not None:
            model.scheduler_state_dict = checkpoint["scheduler"]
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
        Create an optimized model using Optuna. The model is trained on the training dataset and the metric to optimize is the loss on the evaluation dataset at the last epoch
        or, if ``save_best`` is ``True``, the lowest one of the training: the one of the model that ``save_best`` keeps. ``early_stopping_patience`` is applied as in ``fit``.
        The search space is sampled with ``pyLOM.NN.utils.suggest_params``: a pair of numbers ``(low, high)`` is a range, any other tuple or list is a list of choices
        (e.g. activation functions), a dictionary with a ``"type"`` key is an explicit specification (``"int"``, ``"float"``, ``"categorical"``, ``"pow2"``, ``"towards_one"``, ``"batch_scaled"``),
        any other dictionary is searched recursively, and any other value is fixed. ``"pow2"``, ``"towards_one"`` and ``"batch_scaled"`` are ordered values, as samplers such as QMC
        (which samples categorical parameters at random) need.

        Trials whose loss is not finite, or that run out of memory, are pruned. With ``save_best``, a trial that diverges keeps the loss of its best epoch, and is only pruned
        if no evaluation loss is finite. The number of epochs trained is stored in the user attribute ``epochs_trained`` of each trial. The parameters of any trial of the study
        can be recovered with ``trial_params``.

        If ``optuna_optimizer`` has ``seeds``, each trial trains one model per seed, and its value is the mean over the seeds of the metric of each model
        (see ``pyLOM.NN.optimizer.run_trial``).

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
        # Optuna samples the parameters in each process on its own, but ddp needs the same model in all of them
        if optimization_params.get("ddp", False):
            raiseError("<create_optimized_model> does not support <ddp=True>: each process would run a different study")
        input_dim, output_dim = train_dataset[0][0].shape[0], train_dataset[0][1].shape[0]
        # The metric of each trial is an evaluation loss
        if eval_dataset is None:
            raiseError("<create_optimized_model> needs an <eval_dataset> to compute the metric to optimize")
        default_epochs = inspect.signature(cls.fit).parameters["epochs"].default

        def build_model(params):
            r"""
            New model of the trial.

            Args:
                params (Dict): Parameters of the trial, including its ``seed``.
            """
            return cls(input_dim, output_dim, **{"verbose": False, **params})

        def optimization_function(trial) -> float:
            r"""
            Objective of the study: samples the parameters of the trial and returns its value (see ``run_trial``).

            Args:
                trial (optuna.Trial): The trial.
            """
            training_params = suggest_params(optimization_params, trial)
            return run_trial(trial, optuna_optimizer, build_model, training_params, train_dataset, eval_dataset, default_epochs)

        best_params = optuna_optimizer.optimize(objective_function=optimization_function)
        # The values of the parameters sampled through another one (e.g. pow2, through its exponent)
        best_params = cls.trial_params(optimization_params, _flatten_params(best_params))

        # Update params with best ones
        OptunaOptimizer.apply_to(optimization_params, optimized_params=best_params)

        return cls(input_dim, output_dim, **optimization_params), optimization_params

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
            >>> params = MLP.trial_params(optimization_params, study.best_trial.params)
            >>> model = MLP(input_size, output_size, **params)
            >>> model.fit(train_dataset, eval_dataset, **params)
        """
        return _trial_params(optimization_params, params)
