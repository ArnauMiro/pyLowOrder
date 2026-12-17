#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# NN loss functions.
#
# Last rev: 14/12/2026

import torch 

from abc                import ABC, abstractmethod

from .utils.distributed import batch_mean, batch_sum

class BaseLossFunction(torch.nn.Module, ABC):
    r"""
    Base abstract class for loss functions. 
    All loss functions must inherit from this class and implement the forward method, which computes the loss given a model and a batch of data.

    In distributed training, ``model`` is wrapped in ``DistributedDataParallel``, the batch is the part of the effective batch of this process, and the gradients are averaged over the processes.
    To get the loss and the gradient of the effective batch:

        - The forward passes must call ``model``, not ``model.module``, or the gradients are not averaged.
        - A mean over the samples of the batch (e.g. the MSE) needs nothing else.
        - Any other statistic of the batch or a sum over it must be computed with ``batch_mean(tensor, model)`` or ``batch_sum(tensor, model)`` (from ``pyLOM.NN.utils.distributed``). They reduce it over all the processes with DDP, and are ``tensor.mean()`` and ``tensor.sum()`` otherwise.
    """
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, model, batch):
        r"""
        Compute the loss of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"`` and ``"y"`` (and the neighbors, for the losses that use them).

        Returns:
            torch.Tensor: The loss value.
        """
        pass

class TorchLossAdapter(BaseLossFunction):
    r"""
    Adapter to wrap standard PyTorch loss functions into the BaseLossFunction interface.
    
    Args:
        torch_loss (torch.nn.Module): An instance of a PyTorch loss function (e.g., ``torch.nn.MSELoss()``).
    """
    def __init__(self, torch_loss):
        super().__init__()
        self.torch_loss = torch_loss

    def forward(self, model, batch):
        r"""
        Compute the wrapped PyTorch loss of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"`` and ``"y"``.

        Returns:
            torch.Tensor: The loss value.
        """
        x, y = batch["x"], batch["y"]
        pred = model(x)
        loss = self.torch_loss(pred, y)
        # A sum over the batch is a sum over the effective batch in distributed training
        if getattr(self.torch_loss, "reduction", None) == "sum":
            loss = batch_sum(loss, model)
        return loss

class GradientWeightedMSE(BaseLossFunction):
    r"""
    Gradient-weighted Mean Squared Error loss function.
    The loss computes the standard MSE between predictions and targets, but weights it by the magnitude of the gradient of the predictions with respect to the input features. 
    This gives more importance to points where the model output changes rapidly with respect to the input, which can help in learning sharper features in the data.
    The weights are normalized with their mean over the batch (over the effective batch in distributed training).
    
    Args:
        alpha (float, optional): Weighting factor for the gradient term. Higher values give more importance to the gradient weighting (default: ``1.0``).
        geom_dim (int, optional): Number of geometric input dimensions to consider for the gradient, e.g., 3 for 3D spatial coordinates (default: ``3``).
        eps (float, optional): Small constant to prevent division by zero when normalizing the gradient magnitude (default: ``1e-8``).
        max_weight (float, optional): Upper bound for the normalized gradient weight. The weight is normalized by its batch mean, so a handful of points whose gradient is much larger than the rest of the batch (shocks, for instance) can reach a weight of order the batch size and dominate the update. ``None`` leaves it unbounded (default: ``None``).
        per_output (bool, optional): If ``False``, a single shared gradient weight is computed per point by differentiating the sum of all outputs. If ``True``, an independent gradient weight is computed for each output variable separately (default: ``False``).
        detach_weight (bool, optional): If ``True``, the weight is a constant of each point for the backward pass (it is detached, with no double backward): the model is trained to reduce the weighted error only. If ``False``, the weight is also differentiated (double backward), so the training also changes the gradient of the predictions with respect to the inputs, which reduces the weight where the error is large (default: ``False``).
    """
    def __init__(
        self,
        alpha: float = 1.0,
        geom_dim: int = 3,
        eps: float = 1e-8,
        max_weight: float = None,
        per_output: bool = False,
        detach_weight: bool = False,
    ):
        super().__init__()
        self.alpha = alpha
        self.geom_dim = geom_dim
        self.eps = eps
        self.max_weight = max_weight
        self.per_output = per_output
        self.detach_weight = detach_weight

    def _shared_grad_weight(
        self,
        pred,
        x,
        model
    ) -> torch.Tensor:
        r"""
        Compute scalar weight per point, shared across all outputs.
        Differentiates the sum of all outputs w.r.t. x, so the gradient reflects the aggregate spatial sensitivity of the model.
        The weight is detached if ``detach_weight`` is ``True``.

        Args:
            pred (torch.Tensor): Predictions, shape (N, n_outputs).
            x (torch.Tensor): Inputs, with ``requires_grad``, shape (N, input_dim).
            model (torch.nn.Module): Model received by the loss, for the mean over the batch.
        """
        grads_full = torch.autograd.grad(
            outputs=pred,
            inputs=x,
            grad_outputs=torch.ones_like(pred),
            create_graph=not self.detach_weight,                    # double backward only if the weight is differentiated
            retain_graph=True,                                      # the graph of pred is still needed by the loss
        )[0]                                                        # [N, input_dim]
        grads_geom = grads_full[:, 0:self.geom_dim]                 # [N, geom_dim]
        grad_norm = torch.norm(grads_geom, dim=1)                   # [N]
        grad_weight = grad_norm / (batch_mean(grad_norm, model) + self.eps)     # [N]
        if self.max_weight is not None:
            grad_weight = grad_weight.clamp(max=self.max_weight)    # [N]
        if self.detach_weight:
            grad_weight = grad_weight.detach()                      # [N]
        return grad_weight.unsqueeze(-1)                            # [N, 1]

    def _per_output_grad_weight(
        self, 
        pred, 
        x,
        model
    ) -> torch.Tensor:
        r"""
        Compute one scalar weight per (point, output) pair.
        Differentiates each output independently, capturing output-specific spatial sensitivity.
        The weights are detached if ``detach_weight`` is ``True``.

        Args:
            pred (torch.Tensor): Predictions, shape (N, n_outputs).
            x (torch.Tensor): Inputs, with ``requires_grad``, shape (N, input_dim).
            model (torch.nn.Module): Model received by the loss, for the mean over the batch.
        """
        grad_weights = []
        for j in range(pred.shape[1]):
            grad_j = torch.autograd.grad(
                outputs=pred[:, j].sum(),
                inputs=x,
                create_graph=not self.detach_weight,                    # double backward only if the weight is differentiated
                retain_graph=True,                                      # the graph of pred is still needed
            )[0]                                                        # [N, input_dim]
            geom_grad_j = grad_j[:, 0:self.geom_dim]                    # [N, geom_dim]
            norm_j = torch.norm(geom_grad_j, dim=1)                     # [N]
            weight_j = norm_j / (batch_mean(norm_j, model) + self.eps)  # [N]
            if self.max_weight is not None:
                weight_j = weight_j.clamp(max=self.max_weight)          # [N]
            grad_weights.append(weight_j)                               # [N]
        grad_weights = torch.stack(grad_weights, dim=1)                 # [N, M]
        return grad_weights.detach() if self.detach_weight else grad_weights

    def forward(
        self, 
        model, 
        batch
    ) -> torch.Tensor:
        
        r"""
        Compute the gradient weighted MSE of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"`` and ``"y"``.

        Returns:
            torch.Tensor: The loss value.
        """
        x, y = batch["x"], batch["y"]

        # Predict outputs with gradient tracking enabled
        x = x.clone().detach().requires_grad_(True)
        pred = model(x)

        # Pointwise squared error [N, M]
        mse_pointwise = (pred - y) ** 2

        # Gradient-based weights [N, 1] or [N, M]
        if self.per_output:
            grad_weight = self._per_output_grad_weight(pred, x, model)
        else:
            grad_weight = self._shared_grad_weight(pred, x, model)

        # Weighted MSE
        weighted_mse = (1.0 + self.alpha * grad_weight) * mse_pointwise
        return weighted_mse.mean()

class NeighborDifferenceMSELoss(BaseLossFunction):
    r"""
    Neighbor Difference Mean Squared Error loss function.
    The loss computes the standard MSE between predictions and targets, but also considers the differences between neighboring points.
    This encourages the model to not only fit the target values at each point but also to match the differences between neighboring points, which can help in learning smoother and more physically consistent models.
    The weights of the differences are normalized with their mean over the batch (over the effective batch in distributed training).

    Args:
        alpha (float, optional): Weighting factor for the neighbor difference term. Higher values give more importance to matching the differences between neighbors (default: ``1.0``).
        eps (float, optional): Small constant to prevent division by zero when normalizing the neighbor differences (default: ``1e-8``).
    """
    def __init__(
        self,
        alpha: float = 1.0,
        eps: float = 1e-8
    ):
        super().__init__()
        self.alpha = alpha
        self.eps = eps

    def forward(
        self,
        model: torch.nn.Module,
        batch
    ) -> torch.Tensor:

        r"""
        Compute the MSE with the neighbor difference term of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"``, ``"x_neighbors"``, ``"y"`` and ``"y_neighbors"``.

        Returns:
            torch.Tensor: The loss value.
        """
        center_x, neighbor_x, center_y, neighbor_y = batch["x"], batch["x_neighbors"], batch["y"], batch["y_neighbors"]
        B, K, input_dim = neighbor_x.shape

        # Predict center and neighbor outputs
        pred_center = model(center_x)

        pred_neighbors = model(neighbor_x.view(-1, input_dim))
        pred_neighbors = pred_neighbors.view(B, K, -1)

        # Standard MSE on center points
        mse_loss = torch.mean((pred_center - center_y) ** 2)

        # Neighbor differences
        diff_true = neighbor_y - center_y.unsqueeze(1)
        diff_pred = pred_neighbors - pred_center.unsqueeze(1)

        diff_weight = torch.norm(diff_true, dim=-1)
        diff_weight = diff_weight / (batch_mean(diff_weight, model) + self.eps)

        loss_diff = torch.mean(diff_weight.unsqueeze(-1) * (diff_pred - diff_true) ** 2)

        # Total loss
        return mse_loss + self.alpha * loss_diff

class HybridGradientNeighborMSELoss(BaseLossFunction):
    r"""
    Hybrid Gradient and Neighbor Mean Squared Error loss function.
    The loss combines the gradient-weighted MSE with the neighbor difference term.
    This encourages the model to fit the target values at each point while also considering the importance of gradients and the consistency of differences between neighboring points.
    Both kinds of weights are normalized with their mean over the batch (over the effective batch in distributed training).

    Args:
        alpha (float, optional): Weighting factor for the gradient term (default: ``1.0``).
        beta (float, optional): Weighting factor for the neighbor difference term (default: ``1.0``).
        geom_dim (int, optional): Number of geometric input dimensions to consider for the gradient, e.g., 3 for 3D spatial coordinates (default: ``3``).
        eps (float, optional): Small constant to prevent division by zero when normalizing the neighbor differences (default: ``1e-8``).
        max_weight (float, optional): Upper bound for the normalized gradient weight (see ``GradientWeightedMSE``). ``None`` leaves it unbounded (default: ``None``).
        detach_weight (bool, optional): Whether the gradient weight is detached (see ``GradientWeightedMSE``) (default: ``False``).
    """
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        geom_dim: int = 3,
        eps: float = 1e-8,
        max_weight: float = None,
        detach_weight: bool = False,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.geom_dim = geom_dim
        self.eps = eps
        self.max_weight = max_weight
        self.detach_weight = detach_weight

    def forward(
        self,
        model: torch.nn.Module,
        batch
    ) -> torch.Tensor:

        r"""
        Compute the gradient weighted MSE with the neighbor difference term of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"``, ``"x_neighbors"``, ``"y"`` and ``"y_neighbors"``.

        Returns:
            torch.Tensor: The loss value.
        """
        center_x, neighbor_x, center_y, neighbor_y = batch["x"], batch["x_neighbors"], batch["y"], batch["y_neighbors"]
        B, K, input_dim = neighbor_x.shape

        # Predict center and neighbor outputs with gradient tracking for center points
        center_x_req = center_x.clone().detach().requires_grad_(True)
        pred_center = model(center_x_req)
        pred_neighbors = model(neighbor_x.view(-1, input_dim))
        pred_neighbors = pred_neighbors.view(B, K, -1) 

        # Gradient-weighted MSE
        mse_pointwise = (pred_center - center_y) ** 2

        grads_full = torch.autograd.grad(
            outputs=pred_center,
            inputs=center_x_req,
            grad_outputs=torch.ones_like(pred_center),
            create_graph=not self.detach_weight,                    # double backward only if the weight is differentiated
            retain_graph=True,                                      # the graph of pred_center is still needed by the loss
        )[0]

        grads_geom = grads_full[:, :self.geom_dim]
        grad_norm = torch.norm(grads_geom, dim=1)
        grad_weight = grad_norm / (batch_mean(grad_norm, model) + self.eps)
        if self.max_weight is not None:
            grad_weight = grad_weight.clamp(max=self.max_weight)
        if self.detach_weight:
            grad_weight = grad_weight.detach()                      # constant of each point for the backward pass

        loss_weighted_mse = torch.mean((1.0 + self.alpha * grad_weight.unsqueeze(-1)) * mse_pointwise)

        # Neighbor difference term
        diff_true = neighbor_y - center_y.unsqueeze(1)
        diff_pred = pred_neighbors - pred_center.unsqueeze(1)

        diff_weight_neighbors = torch.norm(diff_true, dim=-1)
        diff_weight_neighbors = diff_weight_neighbors / (batch_mean(diff_weight_neighbors, model) + self.eps)

        loss_neighbor = torch.mean(diff_weight_neighbors.unsqueeze(-1) * (diff_pred - diff_true) ** 2)

        # Total loss
        return loss_weighted_mse + self.beta * loss_neighbor


class FocalMSELoss(BaseLossFunction):
    r"""
    Focal-style Mean Squared Error for regression.

    Emphasizes harder examples by scaling the squared error with :math:`|e|^\gamma`, with :math:`e` the error.

    Args:
        gamma (float, optional): Focusing parameter (>=0). Common values: 1.0-2.0 (default: ``1.0``).
        reduction (str, optional): ``'mean'`` or ``'sum'`` (default: ``'mean'``).
        eps (float, optional): Small epsilon to avoid zero weights (default: ``1e-6``).
    """

    def __init__(self, gamma: float = 1.0, reduction: str = 'mean', eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction
        self.eps = float(eps)

    def forward(self, a, b) -> torch.Tensor:
        r"""
        Compute the loss. Supports both the legacy ``forward(model, batch)`` and the tensor mode ``forward(output, target)``.

        Args:
            a (torch.nn.Module or torch.Tensor): Model, or predicted output.
            b (dict or torch.Tensor): Batch with the keys ``"x"`` and ``"y"``, or target.

        Returns:
            torch.Tensor: The loss value.
        """
        if isinstance(b, dict):
            model, batch = a, b
            x, y = batch["x"], batch["y"]
            pred = model(x)
        else:
            model, pred, y = None, a, b

        diff = pred - y
        mse = diff.pow(2)
        weights = (diff.abs() + self.eps).pow(self.gamma)
        loss = weights * mse
        if self.reduction == 'sum':
            return batch_sum(loss, model)
        return loss.mean()
