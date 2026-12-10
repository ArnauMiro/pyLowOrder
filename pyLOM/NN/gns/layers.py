import torch
from torch import Tensor
import torch.nn as nn
from torch.nn import ELU
from torch_geometric.nn import MessagePassing

from ... import cr

class GNSMLP(nn.Module):
    r"""
    Simple feedforward MLP with activation and dropout, designed for internal use in GNS.

    Args:
        input_size (int): Input size.
        output_size (int): Output size.
        hidden_size (int): Number of units in each hidden layer.
        num_hidden_layers (int, optional): Number of hidden layers (default: ``1``).
        drop_p (float, optional): Dropout probability (default: ``0.5``).
        activation (nn.Module, optional): Activation function (default: ``ELU()``).
    """
    def __init__(self, input_size, output_size, hidden_size, num_hidden_layers=1, drop_p=0.5, activation=ELU()):
        super().__init__()
        self.layers = nn.ModuleList()

        self.layers.append(nn.Linear(input_size, hidden_size))
        for _ in range(num_hidden_layers - 1):
            self.layers.append(nn.Linear(hidden_size, hidden_size))
        self.layers.append(nn.Linear(hidden_size, output_size))

        self.activation = activation
        self.dropout = nn.Dropout(p=drop_p)

    @cr('GNSMLP.forward')
    def forward(self, x: Tensor) -> Tensor:
        r"""
        Apply the hidden layers with activation and dropout and return the output of the last linear layer.

        Args:
            x (torch.Tensor): Input features.

        Returns:
            torch.Tensor: Output features.
        """
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
            x = self.dropout(x)
        return self.layers[-1](x)



class MessagePassingLayer(MessagePassing):
    r"""
    Message passing layer using mean aggregation and MLPs for message and update functions.

    Args:
        in_channels (int): Input feature size for messages.
        out_channels (int): Output feature size after message passing.
        hidden_size (int): Hidden size for internal MLPs.
        message_hidden_layers (int, optional): Number of hidden layers in the message MLP (default: ``1``).
        update_hidden_layers (int, optional): Number of hidden layers in the update MLP (default: ``1``).
        activation (nn.Module, optional): Activation function (e.g., nn.ELU()) (default: ``ELU()``).
        drop_p (float, optional): Dropout probability (default: ``0.0``).
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_size: int,
        message_hidden_layers: int = 1,
        update_hidden_layers: int = 1,
        activation: nn.Module = ELU(),
        drop_p: float = 0.0,
    ):
        super().__init__(aggr='mean')
        self.phi = GNSMLP(
            input_size=in_channels,
            output_size=out_channels,
            hidden_size=hidden_size,
            num_hidden_layers=message_hidden_layers,
            drop_p=drop_p,
            activation=activation,
        )

        self.gamma = GNSMLP(
            input_size=2 * out_channels,
            output_size=out_channels,
            hidden_size=hidden_size,
            num_hidden_layers=update_hidden_layers,
            drop_p=drop_p,
            activation=activation,
        )

    @cr('MessagePassingLayer.forward')
    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        r"""
        Propagate messages and return updated node embeddings.

        Args:
            x (torch.Tensor): Node features.
            edge_index (torch.Tensor): Edge connectivity in COO format [2, num_edges].
            edge_attr (torch.Tensor): Edge features.

        Returns:
            torch.Tensor: Updated node embeddings.
        """
        return self.propagate(edge_index=edge_index, x=x, edge_attr=edge_attr)

    @cr('MessagePassingLayer.message')
    def message(self, x_i: Tensor, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        r"""
        Build the edge message from the target and source node features and the edge attributes.

        Args:
            x_i (torch.Tensor): Features of the target nodes.
            x_j (torch.Tensor): Features of the source nodes.
            edge_attr (torch.Tensor): Edge features.

        Returns:
            torch.Tensor: Edge messages.
        """
        return self.phi(torch.cat([x_i, x_j, edge_attr], dim=1))

    @cr('MessagePassingLayer.update')
    def update(self, aggr_out: Tensor, x: Tensor) -> Tensor:
        r"""
        Combine the previous node state and the aggregated messages into the next node state.

        Args:
            aggr_out (torch.Tensor): Aggregated messages.
            x (torch.Tensor): Previous node features.

        Returns:
            torch.Tensor: Next node features.
        """
        return self.gamma(torch.cat([x, aggr_out], dim=1))
