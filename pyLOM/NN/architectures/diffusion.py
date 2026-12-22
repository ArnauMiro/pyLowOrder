#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Diffusion architecture for NN Module, based on fluidFlow (optional dependency).
#
# Last rev: 22/12/2026

import shutil
from typing  import Union, Optional
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ...utils.errors import raiseError
from ...utils        import cr


# fluidFlow is optional: without it (or if its import fails) the classes below raise an error when used
try:
    from fluidFlow.dit           import DiT
    from fluidFlow.unet          import Unet1D
    from fluidFlow.flow_matching import create_flow_matching
    from fluidFlow.trainer       import Trainer

except Exception:
    class DiT():
        r"""
        Placeholder for fluidFlow's DiT, raises an error when created because fluidFlow is not available.

        Args:
            *args: Not used.
            **kwargs: Not used.
        """
        def __init__(self,*args,**kwargs):
            raiseError('Package <fluidFlow> should be installed or fixed to use <DiT>')

    class Unet1D():
        r"""
        Placeholder for fluidFlow's Unet1D, raises an error when created because fluidFlow is not available.

        Args:
            *args: Not used.
            **kwargs: Not used.
        """
        def __init__(self,*args,**kwargs):
            raiseError('Package <fluidFlow> should be installed or fixed to use <Unet1D>')

    class Trainer():
        r"""
        Placeholder for fluidFlow's Trainer, raises an error when created because fluidFlow is not available.

        Args:
            *args: Not used.
            **kwargs: Not used.
        """
        def __init__(self,*args,**kwargs):
            raiseError('Package <fluidFlow> should be installed or fixed to use <Trainer>')

    def create_flow_matching(*args,**kwargs):
        r"""
        Placeholder for fluidFlow's create_flow_matching, raises an error when called because fluidFlow is not available.

        Args:
            *args: Not used.
            **kwargs: Not used.
        """
        raiseError('Package <fluidFlow> should be installed or fixed to use <create_flow_matching>')


class Diffusion:
    r"""
    Diffusion model that uses the implementation of fluidFlow (https://github.com/DavidRamosArchilla/FluidFlow).

    Args:
        model (DiT or Unet1D): The neural network to be trained.
        input_size (int): Size of the input data.
        cond_scale (float, optional): Scale of the conditioning, if any (default: ``1``).
        shifted_mu (float, optional): Shift of the mean in the loss calculation (default: ``0``).
        sampler_atol (float, optional): Absolute tolerance of the sampler (default: ``1e-6``).
        sampler_rtol (float, optional): Relative tolerance of the sampler (default: ``1e-3``).
        num_sampling_steps (int, optional): Number of sampling steps to use during training (default: ``50``).
        sampler_timestep_shift (float, optional): Shift of the timestep during sampling (default: ``0.0``).
        sampling_method (str, optional): Sampling method, ``"euler"`` or ``"dopri5"`` (default: ``"euler"``).
        reverse_sampling (bool, optional): Whether to reverse the sampling direction, from x_T to x_0 instead of x_0 to x_T (default: ``False``).
        results_folder (str, optional): Folder where the trainer writes its results (default: ``"./results"``).
        use_cpu (bool, optional): Whether to run on the CPU (default: ``False``).
        **transport_kwargs: Keyword arguments to create the transport object.
    """
    def __init__(
        self,
        model: Union[DiT, Unet1D],
        input_size: int,
        cond_scale: float = 1,
        shifted_mu: float = 0,
        sampler_atol: float = 1e-6,
        sampler_rtol: float = 1e-3,
        num_sampling_steps: int = 50,
        sampler_timestep_shift: float = 0.0,
        sampling_method: str = "euler",
        reverse_sampling: bool = False,
        results_folder: str = "./results",
        use_cpu=False,
        **transport_kwargs,
    ):
    
        self.flow_matching = create_flow_matching(
            model,
            input_size=input_size,
            cond_scale=cond_scale,
            shifted_mu=shifted_mu,
            sampler_atol=sampler_atol,
            sampler_rtol=sampler_rtol,
            num_sampling_steps=num_sampling_steps,
            sampler_timestep_shift=sampler_timestep_shift,
            sampling_method=sampling_method,
            reverse_sampling=reverse_sampling,
            **transport_kwargs,
        )
        self.results_folder = results_folder
        self.use_cpu = use_cpu
        self.trainer =  Trainer(self.flow_matching, [0], results_folder=self.results_folder, use_cpu=use_cpu)  # placeholder until fit() or load() is called

    # ------------------------------------------------------------------

    @cr('Diffusion.fit')
    def fit(
        self,
        dataset: Dataset,
        train_batch_size: int = 16,
        gradient_accumulate_every: int = 1,
        train_lr: float = 1e-4,
        train_num_steps: int = 100_000,
        ema_update_every: int = 10,
        ema_decay: float = 0.995,
        adam_betas: tuple = (0.9, 0.99),
        save_and_sample_every: int = 1000,
        amp: bool = False,
        mixed_precision_type: str = "bf16",
        split_batches: bool = True,
        max_grad_norm: Optional[float] = None,
        dataset_test: Optional[Dataset] = None,
        eta_min_scheduler: Optional[float] = None,
        compile_model: bool = False,
        use_fsdop: bool = False,
        use_muon: bool = False,
    ):
        """
        Train the flow matching model on the provided dataset.
    
        Args:
            dataset (Dataset): The training dataset.
            train_batch_size (int, optional): Batch size for training (default: ``16``).
            gradient_accumulate_every (int, optional): Number of steps to accumulate gradients (default: ``1``).
            train_lr (float, optional): Learning rate for the optimizer (default: ``1e-4``).
            train_num_steps (int, optional): Total number of training steps (default: ``100000``).
            ema_update_every (int, optional): Frequency of EMA updates in steps (default: ``10``).
            ema_decay (float, optional): Decay rate for exponential moving average (default: ``0.995``).
            adam_betas (tuple, optional): Beta coefficients for the Adam optimizer (default: ``(0.9, 0.99)``).
            save_and_sample_every (int, optional): Frequency of saving checkpoints and sampling in steps (default: ``1000``).
            amp (bool, optional): Whether to use automatic mixed precision (default: ``False``).
            mixed_precision_type (str, optional): Type of mixed precision ('bf16' or 'fp16') (default: ``"bf16"``).
            split_batches (bool, optional): Whether to split batches across devices (default: ``True``).
            max_grad_norm (Optional[float], optional): Maximum gradient norm for clipping (default: ``None``).
            dataset_test (Optional[Dataset], optional): Optional test dataset for validation (default: ``None``).
            eta_min_scheduler (Optional[float], optional): Minimum learning rate for the scheduler (default: ``None``).
            compile_model (bool, optional): Whether to compile the model (default: ``False``).
            use_fsdop (bool, optional): Whether to use fully sharded data parallel (default: ``False``).
            use_muon (bool, optional): Whether to use Muon optimizer (default: ``False``).
    
        Returns:
            dict: Training history, with the keys:

            - ``'train_loss'``: training loss values.
            - ``'test_loss'``: test loss values (if dataset_test is provided).
        """
        self.trainer = Trainer(
            self.flow_matching,
            dataset,
            results_folder=self.results_folder,
            train_batch_size=train_batch_size,
            gradient_accumulate_every=gradient_accumulate_every,
            train_lr=train_lr,
            train_num_steps=train_num_steps,
            ema_update_every=ema_update_every,
            ema_decay=ema_decay,
            adam_betas=adam_betas,
            save_and_sample_every=save_and_sample_every,
            amp=amp,
            mixed_precision_type=mixed_precision_type,
            split_batches=split_batches,
            max_grad_norm=max_grad_norm,
            dataset_test=dataset_test,
            eta_min_scheduler=eta_min_scheduler,
            compile_model=compile_model,
            use_fsdop=use_fsdop,
            use_muon=use_muon,
            use_cpu=self.use_cpu,
        )
        self.trainer.train()
        return {"train_loss": self.trainer.loss_history, "test_loss": self.trainer.test_loss_history}

    @cr('Diffusion.predict')
    def predict(
        self,
        dataset: Dataset,
        batch_size: Optional[int] = None,
        **sampling_kwargs,
    ) -> np.ndarray:
        r"""
        Generate samples conditioned on the classes in ``dataset``.

        Args:
            dataset (torch.utils.data.Dataset): Dataset with the conditioning classes.
            batch_size (int, optional): Batch size, the one of the trainer if ``None`` (default: ``None``).
            **sampling_kwargs: Arguments passed to the sampler.

        Returns:
            np.ndarray: Samples, shape (N, channels, seq_len). Only meaningful on rank 0; the other ranks get an empty array.
        """
        if self.trainer is None:
            raiseError("Call fit() or load() before predict().")

        bs = batch_size or self.trainer.batch_size
        samples, _ = self.trainer.eval_model(dataset, batch_size=bs, use_autocast=True, **sampling_kwargs)

        if samples is None:
            return np.array([])  # non-main process in distributed run

        return samples.cpu().numpy()

    # ------------------------------------------------------------------
    # Internal milestone label used to bridge Trainer's naming convention
    # ------------------------------------------------------------------
    _MILESTONE = "checkpoint"

    @cr('Diffusion.save')
    def save(self, path: str) -> None:
        r"""
        Save a checkpoint to an arbitrary file path.

        Args:
            path (str): Path of the checkpoint file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        staging_folder = path.parent / f"_tmp_{path.stem}"
        staging_folder.mkdir(parents=True, exist_ok=True)
        original_folder = self.trainer.results_folder
        try:
            self.trainer.results_folder = staging_folder
            model_state_dict = self.trainer.accelerator.get_state_dict(self.trainer.model)
            self.trainer.save(self._MILESTONE, model_state_dict)
            shutil.move(str(staging_folder / f"model-{self._MILESTONE}.pt"), str(path))
        finally:
            self.trainer.results_folder = original_folder
            if staging_folder.exists():
                shutil.rmtree(staging_folder)

    @cr('Diffusion.load')
    def load(self, path: str) -> "Diffusion":
        r"""
        Restore a checkpoint from an arbitrary file path.

        Args:
            path (str): Path of the checkpoint file.

        Returns:
            Diffusion: The model itself, with the checkpoint loaded.
        """
        path = Path(path)
        if not path.exists():
            raiseError(f"Checkpoint not found: {path}")

        staging_folder = path.parent / f"_tmp_{path.stem}"
        staging_folder.mkdir(parents=True, exist_ok=True)
        original_folder = self.trainer.results_folder
        try:
            shutil.copy(str(path), str(staging_folder / f"model-{self._MILESTONE}.pt"))
            self.trainer.results_folder = staging_folder
            self.trainer.load(self._MILESTONE)
        except RuntimeError:
            self.trainer.model = torch.compile(self.trainer.model)
            self.trainer.load(self._MILESTONE)
        finally:
            self.trainer.results_folder = original_folder
            if staging_folder.exists():
                shutil.rmtree(staging_folder)
        return self
 
