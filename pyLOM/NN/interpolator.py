#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# NN interpolation routines.
#
# Last rev: 11/12/2026

import torch
import numpy as np

from abc import ABC, abstractmethod
from scipy.optimize import minimize, LinearConstraint, OptimizeResult
import scipy.sparse as sp

from ..dataset          import Dataset as pyLOMDataset
from ..utils.errors     import raiseError, raiseWarning
from ..                 import pprint


# Condition number of the constraint system of adjust_field_closed_form above which it warns
_COND_WARNING = 1e12


class BaseObjective(ABC):
    r"""
    Base class for objective functions used in field optimization.
    It defines the interface for the objective function, its gradient,
    and the Hessian-vector product, as required by second-order optimizers.

    Args:
        field_ref (np.ndarray): Reference field.
        **kwargs: Not used.
    """
    def __init__(self, field_ref: np.ndarray, **kwargs):
        self.field_ref = field_ref

    @abstractmethod
    def fun(self, x: np.ndarray) -> float:
        r"""
        Evaluate the objective function.

        Args:
            x (np.ndarray): Modified field.
        
        Returns:
            float: The value of the objective function.
        """
        pass

    @abstractmethod
    def jac(self, x: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the gradient of the objective function.

        Args:
            x (np.ndarray): Modified field.

        Returns:
            np.ndarray: The gradient of the objective function.
        """
        pass

    @abstractmethod
    def hessp(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        r"""
        Compute the Hessian-vector product of the objective function.

        Args:
            x (np.ndarray): Modified field.
            v (np.ndarray): Direction tensor.

        Returns:
            np.ndarray: The Hessian-vector product H(x) @ v of the objective function.
        """
        pass

class MSEObjective(BaseObjective):
    r"""
    Mean squared error objective function for field optimization.

    Args:
        field_ref (np.ndarray): Reference field.
    """
    def __init__(
        self,
        field_ref: np.ndarray,
    ):
        self.field_ref = field_ref

    def fun(
        self,
        field_mod: np.ndarray,
        **kwargs: dict,
    ) -> float:
        r"""
        Objective function to minimize the difference between the modified and original field.

        Args:
            field_mod (np.ndarray): Modified field.
            **kwargs: Additional arguments.

        Returns:
            float: The sum of squared differences between the modified and original field.
        """
        return np.sum((field_mod - self.field_ref) ** 2)

    def jac(
        self,
        field_mod: np.ndarray,
        **kwargs: dict,
    ) -> np.ndarray:
        r"""
        Gradient of the objective function to minimize the difference between the modified and original field.

        Args:
            field_mod (np.ndarray): Modified field.
            **kwargs: Additional arguments.

        Returns:
            np.ndarray: The gradient of the sum of squared differences between the modified and original field.
        """
        return 2.0 * (field_mod - self.field_ref)

    def hessp(
        self,
        x: np.ndarray,
        v: np.ndarray,
        **kwargs: dict,
    ) -> np.ndarray:
        r"""
        Hessian-vector product of the objective function to minimize the difference between the modified and original field.

        Args:
            x (np.ndarray): Current point.
            v (np.ndarray): Direction tensor.
            **kwargs: Not used.

        Returns:
            np.ndarray: The Hessian-vector product of the sum of squared differences between the modified and original field.
        """
        return 2.0 * v

class AreaWeightedObjective(BaseObjective):
    r"""
    Area-weighted objective function for surface field optimization.

    Args:
        field_ref (np.ndarray): Reference field.
        areas (np.ndarray): Area associated with each surface element.
        normalize (bool, optional): Whether to normalize by total area (default: ``True``).
    """
    def __init__(
        self,
        field_ref: np.ndarray,
        areas: np.ndarray,
        normalize: bool = True,
    ):
        self.field_ref = field_ref
        self.areas = areas
        self.normalize = normalize

    def fun(
        self,
        field_mod: np.ndarray,
        **kwargs: dict,
    ) -> float:
        r"""
        Area-weighted mean squared error objective function.

        Args:
            field_mod (np.ndarray): Modified field.
            **kwargs: Not used.

        Returns:
            float: Area-weighted squared error.
        """
        error_sq = (field_mod - self.field_ref) ** 2
        weighted_error = self.areas * error_sq

        if self.normalize:
            return np.sum(weighted_error) / np.sum(self.areas)
        else:
            return np.sum(weighted_error)

    def jac(
        self,
        field_mod: np.ndarray,
        **kwargs: dict,
    ) -> np.ndarray:
        r"""
        Gradient of the area-weighted objective function.

        Args:
            field_mod (np.ndarray): Modified field.
            **kwargs: Not used.

        Returns:
            np.ndarray: Gradient of the area-weighted squared error.
        """
        if self.normalize:
            return 2.0 * self.areas * (field_mod - self.field_ref) / np.sum(self.areas)
        else:
            return 2.0 * self.areas * (field_mod - self.field_ref)

    def hessp(
        self,
        x: np.ndarray,
        v: np.ndarray,
        **kwargs: dict,
    ) -> np.ndarray:
        r"""
        Hessian-vector product of the area-weighted objective function.

        Args:
            x (np.ndarray): Modified field.
            v (np.ndarray): Direction tensor.
            **kwargs: Not used.

        Returns:
            np.ndarray: Hessian-vector product of the area-weighted squared error.
        """
        if self.normalize:
            return 2.0 * self.areas * v / np.sum(self.areas)
        else:
            return 2.0 * self.areas * v

class AreaWeightedRelativeMSEObjective(BaseObjective):
    r"""
    Area-weighted relative mean squared error objective function.
    Penalizes relative deviations with respect to the reference field.

    Args:
        field_ref (np.ndarray): Reference field.
        areas (np.ndarray): Area associated with each surface element.
        eps (float, optional): Regularization parameter to avoid division by zero (default: ``1e-6``).
        normalize (bool, optional): Whether to normalize by total weighted area (default: ``True``).
    """

    def __init__(
        self,
        field_ref: np.ndarray,
        areas: np.ndarray,
        eps: float = 1e-6,
        normalize: bool = True,
    ):
        self.field_ref = field_ref
        self.areas = areas
        self.eps = eps
        self.normalize = normalize

        self._denom = np.abs(self.field_ref) + self.eps
        self._weights = self.areas / (self._denom ** 2)

        if self.normalize:
            self._norm_factor = np.sum(self.areas)
        else:
            self._norm_factor = 1.0

    def fun(
        self,
        x: np.ndarray,
        **kwargs: dict,
    ) -> float:
        r"""
        Area-weighted relative mean squared error objective function.

        Args:
            x (np.ndarray): Modified field.
            **kwargs: Not used.

        Returns:
            float: Value of the objective function.
        """
        diff = x - self.field_ref
        return np.sum(self._weights * diff ** 2) / self._norm_factor

    def jac(
        self,
        x: np.ndarray,
        **kwargs: dict,
    ) -> np.ndarray:
        r"""
        Gradient of the area-weighted relative objective function.

        Args:
            x (np.ndarray): Modified field.
            **kwargs: Not used.

        Returns:
            np.ndarray: Gradient of the objective function.
        """
        return 2.0 * self._weights * (x - self.field_ref) / self._norm_factor

    def hessp(
        self,
        x: np.ndarray,
        v: np.ndarray,
        **kwargs: dict,
    ) -> np.ndarray:
        r"""
        Hessian-vector product of the area-weighted relative objective function.

        Args:
            x (np.ndarray): Modified field.
            v (np.ndarray): Direction tensor.
            **kwargs: Not used.

        Returns:
            np.ndarray: Hessian-vector product H(x) @ v.
        """
        return 2.0 * self._weights * v / self._norm_factor

class Interpolator():
    r"""
    Adjust the fields of a dataset so that they satisfy given constraints while staying close to the original values.

    Args:
        dataset (pyLOMDataset): Dataset that holds the fields to adjust.
    """
    def __init__(
        self, 
        dataset: pyLOMDataset,
    ):
        self.dataset = dataset

    def objective_mse_torch(
        field_mod: torch.Tensor, 
        field_ref: torch.Tensor, 
        **kwargs: dict,
    )-> torch.Tensor:
        r"""
        Objective function to minimize the difference between the modified and original field.

        Args:
            field_mod (torch.Tensor): Modified field.
            field_ref (torch.Tensor): Original field.
            **kwargs: Additional arguments.

        Returns:
            torch.Tensor: The sum of squared differences between the modified and original field.
        """
        mse_loss = torch.nn.MSELoss(reduction='sum')
        return mse_loss(field_mod, field_ref)

    def multitarget_equality_penalty(
        field_mod: torch.Tensor,
        penalty_func: callable,
        target_names: list,
        ref_values: dict, 
        penalty_args: dict, 
        **kwargs,
    )-> torch.Tensor:
        r"""
        Multitarget equality penalty function to ensure the modified field matches the reference values.
        
        Args:
            field_mod (torch.Tensor): Modified field.
            penalty_func (callable): Function to compute the penalty.
            target_names (list): List of target names.
            ref_values (dict): Dictionary with reference values for each target.
            penalty_args (dict): Additional arguments for the penalty function.
            **kwargs: Additional arguments.
        
        Returns:
            torch.Tensor: The sum of squared differences between the modified field and the reference values.
        """
        targets = penalty_func(field_mod, **penalty_args)
        penalty = 0.0
        epsilon = 1e-8
        ref0 = abs(ref_values[target_names[0]].detach()) + epsilon
        for i, name in enumerate(target_names):
            ref_val = abs(ref_values[name].detach()) + epsilon
            factor = ref0 / ref_val
            diff = (targets[i] - ref_values[name])**2
            penalty += diff * factor
        return penalty

    def get_opt_params_for_case(
        dataset: pyLOMDataset,
        i: int,
        **kwargs,
    )-> dict:
        r"""
        Get optimization parameters for a specific case.

        Args:
            dataset (pyLOMDataset): The dataset containing the fields.
            i (int): Index of the current case.
            **kwargs: Additional arguments.
        
        Returns:
            dict: A dictionary containing the optimization parameters.
        """
        mapping = kwargs.get('opt_param_config', {})

        ref_values = {}
        penalty_args = kwargs.get('penalty_args', {})

        for original_name, (source_type, func_arg_name) in mapping.items():
            if source_type == 'get_variable':
                val = dataset.get_variable(original_name)[i]
            elif source_type == 'field':
                val = dataset[original_name]
            else:
                raiseError(f"Unknown source type '{source_type}' for variable '{original_name}'")

            if func_arg_name in kwargs.get('target_names', []):
                ref_values[func_arg_name] = torch.as_tensor(val, dtype=torch.float64)
            else:
                penalty_args[func_arg_name] = torch.as_tensor(val, dtype=torch.float64)

        return {
            'ref_values': ref_values,
            'penalty_args': penalty_args,
            'penalty_func': kwargs.get('penalty_func'),
            'target_names': kwargs.get('target_names'),
        }
    
    def create_linear_constraint(
        constr_jac: callable,
        target_names: list,
        ref_values: dict,
        penalty_args: dict,
        **kwargs,
    ):
        r"""
        Build the linear equality constraint used by :meth:`adjust_field_second_order`.

        Args:
            constr_jac (callable): Function that takes ``penalty_args`` as keyword arguments and returns one jacobian per target.
            target_names (list): Names of the targets, in the same order as the jacobians.
            ref_values (dict): Reference value of each target, keyed by name.
            penalty_args (dict): Keyword arguments passed to ``constr_jac``.
            **kwargs: Not used.

        Returns:
            LinearConstraint: Constraint ``A x = b``, where ``A`` stacks the jacobians as a sparse matrix and ``b`` holds the reference values.
        """
        constrains_jac = constr_jac(**penalty_args)
        A = sp.vstack([sp.csr_matrix(jac) for jac in constrains_jac], format='csr')
        b = np.array([ref_values[name].item() for name in target_names], dtype=np.float64)

        return LinearConstraint(A, lb=b, ub=b)

    def adjust_field_first_order(
        self,
        fieldname: str,
        obj_func: callable = objective_mse_torch,
        get_opt_param_func: callable = get_opt_params_for_case,
        constr_func: callable = multitarget_equality_penalty,
        optimizer_class: torch.optim.Optimizer = torch.optim.Adam,
        schduler_class: torch.optim.lr_scheduler._LRScheduler = torch.optim.lr_scheduler.StepLR,
        opt_config: dict = None,
        disp_progress: tuple = (False, 0),
        **kwargs
    )-> tuple[pyLOMDataset, list]:
        r"""
        Adjusts a field in the dataset using an optimization algorithm.

        Args:
            fieldname (str): Name of the field to be adjusted.
            obj_func (callable, optional): Objective function to minimize (default: :meth:`objective_mse_torch`).
            get_opt_param_func (callable, optional): Function to get optimization parameters (default: :meth:`get_opt_params_for_case`).
            constr_func (callable, optional): Constraint function to apply (default: :meth:`multitarget_equality_penalty`).
            optimizer_class (torch.optim.Optimizer, optional): Optimizer class to use (default: ``torch.optim.Adam``).
            schduler_class (torch.optim.lr_scheduler._LRScheduler, optional): Learning rate scheduler class (default: ``torch.optim.lr_scheduler.StepLR``).
            opt_config (dict, optional): Configuration for the optimizer (default: ``None``).

                - niter (int): Number of iterations (default: ``1000``).
                - lr (float): Learning rate (default: ``1e-2``).
                - lr_step_size (int): Step size for the learning rate scheduler (default: ``1``).
                - lr_gamma (float): Gamma for the learning rate scheduler (default: ``0.999``).
                - penalty_factor (float): Penalty factor for the constraint function (default: ``1e5``).
                - tolerance (float): Tolerance for early stopping (default: ``1e-9``).
                - patience (int): Number of iterations with no improvement before stopping (default: ``10``).
            disp_progress (tuple, optional): Tuple containing a boolean for displaying progress and an integer for the display frequency (default: ``(False, 0)``).
            **kwargs: Additional arguments for the objective and constraint functions.

        Returns:
            tuple: A tuple containing the modified dataset and a list of losses for each case.
        """
        default_config = {
            'niter': 1000,
            'lr': 1e-2,
            'lr_step_size': 1,
            'lr_gamma': 0.999,
            'penalty_factor': 1e5,
            'tolerance': 1e-9,
            'patience': 10,
        }

        if opt_config is None:
            opt_config = {}
        config = {**default_config, **opt_config}

        field = self.dataset[fieldname]
        field_mod = field.copy()
        field_losses = []

        def closure(colTensor, colTensor0, opt_vars):
            optimizer.zero_grad()
            obj_loss = obj_func(colTensor, colTensor0, **opt_vars)
            if constr_func is not None:
                penalty = constr_func(colTensor, **opt_vars)
                total_loss = obj_loss + config['penalty_factor'] * penalty
                total_loss.backward()
                return total_loss, obj_loss, penalty
            else:
                total_loss = obj_loss
                total_loss.backward()
                return total_loss, obj_loss, torch.tensor(0.0)

        for i, col in enumerate(field.T):
            colTensor = torch.tensor(col, requires_grad=True)
            colTensor0 = colTensor.clone().detach()
            opt_vars = get_opt_param_func(self.dataset, i, **kwargs)

            optimizer = optimizer_class([colTensor], lr=config['lr'])
            scheduler = schduler_class(optimizer, step_size=config['lr_step_size'], gamma=config['lr_gamma'])
            losses = []

            if disp_progress[0]:
                pprint(0, f"\nCase {i}:")

            prev_loss = float('inf')
            n_improvement = 0

            for epoch in range(config['niter']):
                total_loss, obj_loss, penalty = optimizer.step(lambda: closure(colTensor, colTensor0, opt_vars))
                scheduler.step()
                losses.append([obj_loss.item(), penalty.item(), total_loss.item()])

                if disp_progress[0] and (epoch % disp_progress[1] == 0):
                    pprint(0, f"Epoch {epoch:4}: Total Loss = {total_loss.item():.2e}, Objective = {obj_loss.item():.2e}, Penalty = {penalty.item():.2e}")

                loss_diff = abs(prev_loss - total_loss.item())
                prev_loss = total_loss.item()
                if loss_diff < config['tolerance']:
                    n_improvement += 1
                else:
                    n_improvement = 0
                if n_improvement >= config['patience']:
                    pprint(0, f"Early stopping at epoch {epoch}, no significant improvement.")
                    break
                if epoch >= config['niter'] - 1:
                    pprint(0, f"Reached maximum number of epochs ({config['niter']}). Stopping.")
                    break

            field_mod[:, i] = colTensor.detach().numpy()
            field_losses.append(losses)

        ndim = self.dataset.info(fieldname)['ndim']
        self.dataset.add_field(varname=fieldname + 'Adjusted', ndim=ndim, var=field_mod)
        return self.dataset, field_losses

    def adjust_field_second_order(
        self,
        fieldname: str,
        constr_jac: callable,
        objective_class: type[BaseObjective],
        objective_kwargs: dict | None = None,
        get_opt_param_func: callable = get_opt_params_for_case,
        create_linear_constraint: callable = create_linear_constraint,
        **kwargs
    )-> tuple[pyLOMDataset, list]:
        r"""
        Adjust a field in the dataset with a second order optimizer.

        Each column of the field is optimized separately with the scipy ``trust-constr`` method under a linear equality constraint.
        The adjusted field is added to the dataset as ``<fieldname>Adjusted``.

        Args:
            fieldname (str): Name of the field to be adjusted.
            constr_jac (callable): Function that returns the jacobians of the constraints (see :meth:`create_linear_constraint`).
            objective_class (type[BaseObjective]): Objective function class, built for each column with ``field_ref`` and ``objective_kwargs``.
            objective_kwargs (dict, optional): Extra keyword arguments for ``objective_class`` (default: ``None``).
            get_opt_param_func (callable, optional): Function to get the optimization parameters of each column (default: :meth:`get_opt_params_for_case`).
            create_linear_constraint (callable, optional): Function that builds the linear constraint (default: :meth:`create_linear_constraint`).
            **kwargs: Additional arguments passed to ``get_opt_param_func``.

        Returns:
            tuple[pyLOMDataset, list]: The dataset with the adjusted field, and the scipy optimization result of each column.
        """
        if objective_kwargs is None:
            objective_kwargs = {}

        field = self.dataset[fieldname]
        field_mod = field.copy()
        field_losses = []

        for i, col in enumerate(field.T):
            colTensor = np.array(col, dtype=np.float64)
            colTensor0 = colTensor.copy()
            opt_vars = get_opt_param_func(self.dataset, i, **kwargs)
            lin_con = create_linear_constraint(constr_jac, **opt_vars)
            obj = objective_class(field_ref=colTensor, **objective_kwargs)

            res = minimize(
                fun=obj.fun,
                x0=colTensor0,
                jac=obj.jac,
                hessp=obj.hessp,
                method='trust-constr',
                constraints=[lin_con],
                options={"verbose": 3, "sparse_jacobian": True},
                tol=1e-8,
            )

            field_mod[:, i] = res.x
            field_losses.append(res)

        ndim = self.dataset.info(fieldname)['ndim']
        self.dataset.add_field(varname=fieldname + 'Adjusted', ndim=ndim, var=field_mod)
        return self.dataset, field_losses

    def constraint_system(
        constr_jac: callable,
        target_names: list,
        ref_values: dict,
        penalty_args: dict,
        **kwargs,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Build the linear equality constraints :math:`\mathbf{A}\mathbf{x} = \mathbf{b}` used by :meth:`adjust_field_closed_form`, as dense float64 arrays.

        Args:
            constr_jac (callable): Function that takes ``penalty_args`` as keyword arguments and returns one jacobian per target (e.g. ``pyLOM.NN.jacobians_pressure``).
            target_names (list): Names of the targets, in the same order as the jacobians.
            ref_values (dict): Reference value of each target, keyed by name.
            penalty_args (dict): Keyword arguments passed to ``constr_jac``. Its tensors should be float64: float32 ones limit the accuracy of the constraints to ~1e-8.
            **kwargs: Not used.

        Returns:
            tuple[np.ndarray, np.ndarray]: The matrix ``A``, with one row per target and one column per value of the field, and the vector ``b`` of the reference values.
        """
        rows = constr_jac(**penalty_args)
        A = np.vstack([torch.as_tensor(row).detach().cpu().double().numpy().reshape(1, -1) for row in rows])
        b = np.array([float(ref_values[name]) for name in target_names], dtype=np.float64)
        return A, b

    def adjust_field_closed_form(
        self,
        fieldname: str,
        constr_jac: callable,
        objective_class: type[BaseObjective],
        objective_kwargs: dict | None = None,
        get_opt_param_func: callable = get_opt_params_for_case,
        constraint_system: callable = constraint_system,
        cond_warning: float = _COND_WARNING,
        **kwargs
    ) -> tuple[pyLOMDataset, list]:
        r"""
        Adjust a field in the dataset with the exact solution of the equality-constrained weighted least-squares problem

        .. math::
            \min_{\mathbf{x}} \; (\mathbf{x} - \mathbf{x}_0)^\top \mathbf{W} (\mathbf{x} - \mathbf{x}_0)
            \quad \text{s.t.} \quad \mathbf{A}\mathbf{x} = \mathbf{b},

        where :math:`\mathbf{x}_0` is the field, :math:`\mathbf{W}` the diagonal weight matrix of the objective and
        :math:`\mathbf{A}\mathbf{x} = \mathbf{b}` the :math:`m` linear constraints (e.g. the conserved aerodynamic
        coefficients). It is the problem that :meth:`adjust_field_second_order` solves iteratively with trust-constr. Its
        solution (KKT conditions and Schur complement of the diagonal block) is

        .. math::
            \mathbf{x} = \mathbf{x}_0 + \mathbf{W}^{-1}\mathbf{A}^\top \boldsymbol{\mu}, \qquad
            (\mathbf{A}\mathbf{W}^{-1}\mathbf{A}^\top)\,\boldsymbol{\mu} = \mathbf{b} - \mathbf{A}\mathbf{x}_0,

        an :math:`m \times m` linear system: :math:`O(n\,m)` operations and memory for a field of size :math:`n`, without
        iterations, and the constraints are satisfied to machine precision. Any number of constraints can be used (e.g.
        global coefficients and loads of spanwise sections). Redundant but consistent constraints (e.g. sectional loads
        that add up to a global one) are handled with a least-squares solution of the :math:`m \times m` system.

        The objective must be a weighted least-squares distance to the field with a constant diagonal Hessian, as
        ``MSEObjective``, ``AreaWeightedObjective`` and ``AreaWeightedRelativeMSEObjective``: its weights are taken from
        ``objective.hessp(x0, 1) / 2`` and must be positive. The adjusted field is added to the dataset as ``<fieldname>Adjusted``.

        Args:
            fieldname (str): Name of the field to be adjusted.
            constr_jac (callable): Function that returns the jacobians of the constraints (see :meth:`constraint_system`).
            objective_class (type[BaseObjective]): Objective function class, built for each column with ``field_ref`` and ``objective_kwargs``.
            objective_kwargs (dict, optional): Extra keyword arguments for ``objective_class`` (default: ``None``).
            get_opt_param_func (callable, optional): Function to get the optimization parameters of each column (default: :meth:`get_opt_params_for_case`).
            constraint_system (callable, optional): Function that builds ``A`` and ``b`` (default: :meth:`constraint_system`).
            cond_warning (float, optional): Condition number of :math:`\mathbf{A}\mathbf{W}^{-1}\mathbf{A}^\top` above which a warning is raised (default: ``1e12``).
            **kwargs: Additional arguments passed to ``get_opt_param_func`` (e.g. ``opt_param_config``, ``target_names``, ``penalty_args``).

        Returns:
            tuple[pyLOMDataset, list]: The dataset with the adjusted field, and one ``scipy.optimize.OptimizeResult`` per column with ``x``, ``fun`` (objective),
            ``multipliers`` (:math:`\boldsymbol{\mu}`), ``constr_violation`` (max :math:`|\mathbf{A}\mathbf{x} - \mathbf{b}|`), and ``cond`` and ``rank`` of :math:`\mathbf{A}\mathbf{W}^{-1}\mathbf{A}^\top`.
        """
        if objective_kwargs is None:
            objective_kwargs = {}

        field = self.dataset[fieldname]
        field_mod = field.copy()
        results = []

        for i, col in enumerate(field.T):
            x0 = np.array(col, dtype=np.float64)
            opt_vars = get_opt_param_func(self.dataset, i, **kwargs)
            A, b = constraint_system(constr_jac, **opt_vars)
            # Cheap shape check: jacobians built for another mesh would otherwise fail with an obscure matmul error
            if A.shape[1] != x0.size:
                raiseError(f"The constraints have <{A.shape[1]}> columns, but the field <{fieldname}> has <{x0.size}> values per column")

            obj = objective_class(field_ref=x0, **objective_kwargs)
            w = 0.5 * np.asarray(obj.hessp(x0, np.ones_like(x0)), dtype=np.float64)
            # Zero weights (e.g. elements without area) would silently give infinite or NaN corrections
            if not np.all(np.isfinite(w)) or np.any(w <= 0):
                raiseError(f"The weights of <{objective_class.__name__}> (diagonal of its Hessian) must be finite and positive")

            WinvAt = A.T / w[:, None]                                   # [n, m]
            S = A @ WinvAt                                              # [m, m], Schur complement
            cond = np.linalg.cond(S)
            # The least-squares solution hides nearly dependent constraints, which can give large corrections
            if cond > cond_warning:
                raiseWarning(f"The constraint system of column <{i}> is ill-conditioned (cond = <{cond:.2e}>): check for redundant or nearly dependent constraints")
            mu, _, rank, _ = np.linalg.lstsq(S, b - A @ x0, rcond=None)
            x = x0 + WinvAt @ mu
            # One step of iterative refinement: removes the rounding error of the solution of the m x m system
            dmu = np.linalg.lstsq(S, b - A @ x, rcond=None)[0]
            x += WinvAt @ dmu
            mu += dmu

            field_mod[:, i] = x
            results.append(OptimizeResult(
                x=x, fun=obj.fun(x), multipliers=mu, constr_violation=np.abs(A @ x - b).max(),
                cond=cond, rank=int(rank), nit=0, success=True, status=0,
                message="Closed-form solution of the equality-constrained least-squares problem",
            ))

        ndim = self.dataset.info(fieldname)['ndim']
        self.dataset.add_field(varname=fieldname + 'Adjusted', ndim=ndim, var=field_mod)
        return self.dataset, results
