# --- batchers used by gns.py ---
import json
from pathlib import Path
from typing import Optional, Union, Sequence
import torch
from torch import Tensor
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph

from . import Graph
from ... import cr
from ...utils import raiseError
from ..utils.optuna_utils import _worker_init_fn
from ..utils.config_schema import SubgraphDataloaderConfig, TorchDataloaderConfig


class _ShapeValidator:
    """
    Input validator for the GNS model.

    This class encapsulates input validation logic for GNS, ensuring that inputs to
    `predict`, `fit`, or other routines conform to the expected shapes and dimensions.

    Supports both raw tensor inputs and datasets containing batched inputs and targets.

    Args:
        input_dim (int): Expected dimensionality of each input vector (D).
        output_dim (int, optional): Expected number of output features (F) per node. Used for target validation.
    """

    def __init__(self, input_dim: int, output_dim: int, num_nodes: int) -> None:
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_nodes = num_nodes

    def validate(self, X: Union[Tensor, TorchDataset]) -> None:
        """
        Validate the input type and shape.

        Args:
            X (Tensor or TorchDataset): Input to validate. Either:

                - Tensor of shape [D]
                - Dataset yielding (x, y) pairs with shapes:
                    - x: [D]
                    - y: [N, F] if `output_dim` is specified

        Note:
            The run is aborted with ``raiseError`` if the input is malformed.
        """
        if isinstance(X, Tensor):
            self._validate_tensor(X)
        elif isinstance(X, TorchDataset):
            self._validate_dataset(X)
        else:
            raiseError(f"Invalid dataset of type {type(X)} for {self.__class__.__name__}")

    def _validate_tensor(self, x: Tensor) -> None:
        r"""
        Check that an input tensor has shape (B,input_dim).

        Args:
            x (torch.Tensor): Inputs.
        """
        if x.ndim != 2:
            raiseError(f"Expected input Tensor of shape [B, D], got {x.shape}")
        if x.shape[1] != self.input_dim:
            raiseError(f"Input feature dimension mismatch: expected {self.input_dim}, got {x.shape[1]}")

    def _validate_dataset(self, dataset: TorchDataset) -> None:
        r"""
        Check the shapes of the first sample of a dataset: inputs (input_dim,) and targets (num_nodes,output_dim).

        Args:
            dataset (torch.utils.data.Dataset): Dataset.
        """
        try:
            sample = dataset[0]
        except Exception:
            raiseError("Failed to access first sample of the dataset for validation.")
        if isinstance(sample, (tuple, list)):
            x_sample, y_sample = sample
        else:
            x_sample, y_sample = sample, None

        if x_sample.ndim != 1:
            raiseError(f"Expected input sample of shape [D], got {x_sample.shape}")
        if x_sample.shape[0] != self.input_dim:
            raiseError(f"Input sample dimension mismatch: expected {self.input_dim}, got {x_sample.shape[0]}")

        if y_sample is not None:
            if y_sample.ndim != 2:
                raiseError(f"Expected target sample of shape [N, F], got {y_sample.shape}")
            if y_sample.shape[0] != self.num_nodes:
                raiseError(f"Target sample node count mismatch: expected {self.num_nodes}, got {y_sample.shape[0]}")
            if y_sample.shape[1] != self.output_dim:
                raiseError(f"Target output dim mismatch: expected {self.output_dim}, got {y_sample.shape[-1]}")


class InputsInjector:
    """
    Prepares (sub)graphs for batched inference or training by injecting global input parameters
    into node features and replicating the graph structure.

    Unlike ``Batch.from_data_list`` this routine performs the concatenation in-place to avoid
    allocating intermediate ``Data`` lists, which keeps memory overhead low and works in
    environments where PyG's higher level batching helpers (e.g. ``NeighborLoader``) are not
    available.

    Args:
        device (Union[str, torch.device]): Target device where the batched graph will reside.

    Note:
        - Node features are repeated B times and concatenated with the B input conditions.
        - Edge indices are offset by N per replica; edge attributes are repeated.
        - When later constructing subgraphs with ``k_hop_subgraph``, PyG may return a boolean
          ``edge_mask``; prefer boolean indexing for ``edge_attr`` on CUDA to avoid
          ``index_select_out_cuda_impl not implemented for 'Bool'``.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device

    @cr('InputsInjector.replicate_inject')
    def replicate_inject(
        self,
        graph: Data,
        inputs_batch: Tensor,
        targets_batch: Optional[Tensor] = None,
    ) -> Data:
        """
        Prepares a batched graph from a single (sub)graph by replicating it across input parameters
        and injecting those into the node features.

        Args:
            graph (Data): A graph with `x`, `edge_index`, `edge_attr`, and `seed_mask`.
            inputs_batch (Tensor): Tensor of shape [B, D] representing B input conditions.
            targets_batch (Optional[Tensor]): Optional tensor of shape [B, N, O] with target node labels (default: ``None``).

        Returns:
            Data: A single `torch_geometric.data.Data` object with:

                - x: shape [B * N, F + D]
                - edge_index: shape [2, B * E]
                - edge_attr: shape [B * E, A]
                - seed_mask: shape [B * N]
                - y (optional): shape [B * N, O]
        """
        # Normalize inputs to 2D [B, D]
        if inputs_batch.ndim == 1:
            inputs_batch = inputs_batch.unsqueeze(0)
        B = inputs_batch.size(0)
        N = getattr(graph, 'num_nodes', None)
        x = getattr(graph, 'x', None)
        edge_attr = getattr(graph, 'edge_attr', None)
        edge_index = getattr(graph, 'edge_index', None)
        seed_mask = getattr(graph, 'seed_mask', None)
        subset = getattr(graph, 'subset', None)

        assert N is not None, "Graph must have 'num_nodes' attribute."
        assert x is not None, "Graph must have 'x' attribute."
        assert edge_index is not None, "Graph must have 'edge_index' attribute."
        assert edge_attr is not None, "Graph must have 'edge_attr' attribute."
        if seed_mask is not None:
            assert subset is not None, "Graph must have 'subset' attribute if 'seed_mask' exists."
        else:
            assert getattr(graph, 'subset', None) is None, "Graph has ambiguous 'subset' attribute without 'seed_mask'."



        # 1. Node features with injected global inputs
        x_repeated = x.repeat(B, 1)                                           # [B*N, F]
        inputs_repeated = inputs_batch.repeat_interleave(N, dim=0)            # [B*N, D]
        x_repeated_injected = torch.cat([inputs_repeated, x_repeated], dim=1) # [B*N, F+D]

        # 2. Edge features
        edge_attr_repeated = edge_attr.repeat(B, 1)                   # [B*E, A]

        # 3. Edge index with offsets
        edge_index_expanded = edge_index.unsqueeze(0).expand(B, -1, -1)       # [B, 2, E]
        node_offset = torch.arange(B, device=graph.edge_index.device).view(B, 1, 1) * N
        edge_index_batch = edge_index_expanded + node_offset
        edge_index_batch = edge_index_batch.permute(1, 0, 2).reshape(2, -1)         # [2, B*E]

        # 4. Seed mask
        all_nodes_are_seeds = torch.ones(N * B, dtype=torch.bool, device=self.device)
        seed_mask_repeated = seed_mask.repeat(B) if seed_mask is not None else all_nodes_are_seeds

        # 5. Targets
        targets_flat = None
        if targets_batch is not None:
            tb = targets_batch[:, subset, :] if subset is not None else targets_batch
            targets_flat = tb.reshape(-1, tb.shape[-1])

        data_kwargs = dict(
            x=x_repeated_injected,
            edge_index=edge_index_batch,
            edge_attr=edge_attr_repeated,
            seed_mask=seed_mask_repeated,
        )

        if targets_flat is not None:
            data_kwargs["y"] = targets_flat

        return Data(**data_kwargs).to(self.device)



class ManualNeighborLoader:
    """
    CPU-based subgraph sampler similar to torch_geometric's NeighborLoader.
    It yields Data subgraphs per node batch (not a `torch.utils.data.DataLoader`).

    This custom loader exists to keep compatibility with deployments where importing
    ``torch_geometric.loader.NeighborLoader`` is not possible (e.g. cluster images lacking the
    extension). Keeping the implementation local also grants fine-grained control over shuffling
    contracts shared with ``_GNSHelpers``.

    Sampling is done on CPU. Only at iteration time are subgraphs moved to the target device.

    Args:
        device (torch.device): Final device to move sampled subgraphs to.
        base_graph (Graph): The base graph from which to sample subgraphs.
        num_hops (int): Number of hops to sample around each seed node.
        batch_size (int, optional): Number of seed nodes per batch (default: ``256``).
        input_nodes (Optional[Union[Tensor, Sequence[int]]]): Optional node indices or mask (default: ``None``).
        shuffle (bool, optional): Whether to shuffle the input nodes each epoch (default: ``True``).
        generator (Optional[torch.Generator]): CPU generator for reproducibility (default: ``None``).
    """

    def __init__(
        self,
        device: torch.device,
        base_graph: Graph,
        num_hops: int,
        batch_size: int = 256,
        input_nodes: Optional[Union[Tensor, Sequence[int]]] = None,
        shuffle: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        self.device = device
        self.base_graph = base_graph
        self.num_hops = num_hops
        self.batch_size = batch_size
        self.shuffle = shuffle
        self._generator = generator

        if input_nodes is None:
            self.input_nodes = torch.arange(base_graph.num_nodes, device="cpu")
        else:
            input_nodes = torch.as_tensor(input_nodes, device="cpu")

            if input_nodes.dtype == torch.bool:
                if input_nodes.ndim != 1 or input_nodes.size(0) != base_graph.num_nodes:
                    raiseError("Boolean mask must have shape [N]")
                self.input_nodes = input_nodes.nonzero(as_tuple=False).view(-1)

            elif input_nodes.dtype in (torch.int32, torch.int64):
                self.input_nodes = input_nodes

            else:
                raiseError("input_nodes must be LongTensor, BoolTensor, or list of ints.")

    def __iter__(self):
        indices = self.input_nodes
        if self.shuffle:
            perm = torch.randperm(indices.size(0), generator=self._generator, device="cpu") \
                if self._generator is not None else \
                torch.randperm(indices.size(0))
            indices = indices[perm]

        for i in range(0, indices.size(0), self.batch_size):
            batch = self.sample(indices[i:i + self.batch_size])
            yield batch.to(self.device)

    def __len__(self) -> int:
        return (self.input_nodes.size(0) + self.batch_size - 1) // self.batch_size

    @cr('ManualNeighborLoader.sample')
    def sample(self, seed_nodes: Tensor) -> Data:
        r"""
        Build one k-hop subgraph batch from the provided seed nodes.

        Args:
            seed_nodes (torch.Tensor): Indices of the seed nodes.

        Returns:
            torch_geometric.data.Data: Subgraph with ``x``, ``edge_index``, ``edge_attr``, ``seed_mask`` (the seed nodes) and ``subset`` (the original indices of its nodes).
        """
        seed_nodes = seed_nodes.to("cpu")

        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            seed_nodes,
            num_hops=self.num_hops,
            edge_index=self.base_graph.edge_index.cpu(),
            relabel_nodes=True
        )

        x = self.base_graph.x[subset]
        edge_attr = self.base_graph.edge_attr[edge_mask]

        seed_mask = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
        seed_mask[mapping] = True

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            seed_mask=seed_mask,
            subset=subset,
        )

        return data



class _GNSHelpers:
    """
    Helper class for initializing DataLoaders and subgraph samplers in GNS.
    This class encapsulates the logic for creating DataLoaders and subgraph samplers
    with consistent parameters, including device handling and reproducibility.

    Args:
        device (torch.device): Device to use for training and inference.
        graph (Graph): The base graph from which to sample subgraphs.
        num_msg_passing_layers (int): Number of message passing layers in the GNS model.
    """

    def __init__(self, device: torch.device, graph: Graph, num_msg_passing_layers: int):
        self.device = device
        self.graph = graph
        self.num_msg_passing_layers = num_msg_passing_layers

    def _check_shuffle_generator_contract(self, *, shuffle: bool, generator: Optional[torch.Generator], ctx: str) -> None:
        """
        Enforce a simple contract to prevent silent RNG misuse:

        - If shuffle is False -> generator MUST be None.
        - If shuffle is True  -> generator MUST NOT be None (for reproducibility).
        """
        if shuffle is False and generator is not None:
            raiseError(f"{ctx}: shuffle=False requires generator=None for clarity and determinism.")
        if shuffle is True and generator is None:
            raiseError(f"{ctx}: shuffle=True requires a torch.Generator for reproducible shuffling.")

    def init_dataloader(
        self,
        X: Union[Tensor, TorchDataset],
        config: TorchDataloaderConfig,
        *,
        generator: Optional[torch.Generator] = None,  # runtime
    ) -> DataLoader:
        """
        Initialize a PyTorch DataLoader using the provided configuration.

        Args:
            X (Tensor or TorchDataset): Input data.
            config (TorchDataloaderConfig): Loader configuration.
            generator (Optional[torch.Generator]): Runtime RNG if shuffling; None otherwise (default: ``None``).

        Returns:
            DataLoader: Configured PyTorch dataloader.
        """
        pin_memory = config.pin_memory
        if pin_memory is None:
            pin_memory = self.device.type == "cuda" and torch.cuda.is_available()

        worker_fn = _worker_init_fn if config.num_workers > 0 else None

        if isinstance(X, Tensor):
            # Full-batch tensor path: no shuffle, no workers, no RNG.
            dataset = TensorDataset(X.cpu())
            return DataLoader(
                dataset,
                batch_size=len(dataset),
                shuffle=False,
                num_workers=0,
                pin_memory=pin_memory,
            )

        if isinstance(X, TorchDataset):
            self._check_shuffle_generator_contract(
                shuffle=config.shuffle,
                generator=generator,
                ctx="DataLoader"
            )
            return DataLoader(
                X,
                batch_size=config.batch_size,
                shuffle=config.shuffle,
                num_workers=config.num_workers,
                pin_memory=pin_memory,
                generator=generator,      # <- runtime generator (may be None)
                worker_init_fn=worker_fn,
            )

        raiseError(f"Unsupported input type for dataloader: {type(X)}")

    def init_subgraph_loader(
        self,
        config: SubgraphDataloaderConfig,
        *,
        generator: Optional[torch.Generator] = None,  # runtime
    ) -> Union[DataLoader, "ManualNeighborLoader"]:
        """
        Initialize a subgraph sampler depending on ``config.mode``:

        - ``"nodes"``: returns a DataLoader of node indices (seed batches), and subgraphs are
          built on-the-fly via ``build_subgraph``.

        - ``"manual"``: returns ``ManualNeighborLoader`` yielding Data subgraphs directly
          (backward compatible path similar to PyG's NeighborLoader).

        Args:
            config (SubgraphDataloaderConfig): Configuration parameters.
            generator (Optional[torch.Generator]): Runtime RNG if shuffling; None otherwise (default: ``None``).

        Returns:
            DataLoader or ManualNeighborLoader: The subgraph loader.
        """
        self._check_shuffle_generator_contract(
            shuffle=config.shuffle,
            generator=generator,
            ctx="SubgraphLoader"
        )

        mode = getattr(config, "mode", "nodes")
        if mode not in {"nodes", "manual"}:
            raiseError(f"Invalid subgraph_loader.mode='{mode}'. Allowed values: 'nodes', 'manual'.")

        input_nodes = config.input_nodes
        if input_nodes is None:
            input_nodes = self._resolve_seed_selector(config, generator=generator)

        if mode == "manual":
            return ManualNeighborLoader(
                device=self.device,
                base_graph=self.graph,
                num_hops=self.num_msg_passing_layers,
                batch_size=config.batch_size,
                input_nodes=input_nodes,
                shuffle=config.shuffle,
                generator=generator,
            )

        # Default: nodes mode
        node_indices = self._resolve_input_nodes(input_nodes)
        return DataLoader(
            node_indices,
            batch_size=config.batch_size,
            shuffle=config.shuffle,
            drop_last=False,
            generator=generator,
            num_workers=0,
        )

    def build_subgraph(self, seed_nodes: Tensor) -> Data:
        """
        Build a k-hop subgraph around the provided seed nodes.

        Args:
            seed_nodes (Tensor): Tensor of node indices (on CPU or GPU).

        Returns:
            Data: Torch Geometric data object containing the subgraph.

        Notes
        -----

        - ``k_hop_subgraph`` returns ``(subset, edge_index, mapping, edge_mask)``. The
          ``edge_mask`` can be a boolean tensor; in that case use boolean indexing
          for ``edge_attr`` to stay backend-safe on CUDA.

        - This function moves only the necessary slices to the model's current device.
        """
        if seed_nodes.ndim > 1:
            seed_nodes = seed_nodes.view(-1)
        seed_nodes_cpu = seed_nodes.to(dtype=torch.long, device="cpu")

        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            seed_nodes_cpu,
            num_hops=self.num_msg_passing_layers,
            edge_index=self.graph.edge_index.cpu(),
            relabel_nodes=True,
        )

        subset_device = subset.to(self.graph.x.device)
        edge_mask_device = edge_mask.to(self.graph.edge_attr.device)

        x = self.graph.x.index_select(0, subset_device)
        if edge_mask_device.dtype == torch.bool:
            edge_attr = self.graph.edge_attr[edge_mask_device]
        else:
            edge_attr = self.graph.edge_attr.index_select(0, edge_mask_device)

        seed_mask = torch.zeros(subset.size(0), dtype=torch.bool, device=self.graph.x.device)
        seed_mask[mapping.to(self.graph.x.device)] = True

        data = Data(
            x=x,
            edge_index=edge_index.to(self.graph.edge_index.device),
            edge_attr=edge_attr,
            seed_mask=seed_mask,
            subset=subset_device,
        )

        return data.to(self.device)

    def _resolve_input_nodes(self, input_nodes: Optional[Union[Tensor, Sequence[int]]]) -> Tensor:
        r"""
        Indices of the seed nodes, from a list of indices or a boolean mask; all the nodes when None.

        Args:
            input_nodes (torch.Tensor or list): Node indices, boolean mask (N,), or None.
        """
        if input_nodes is None:
            return torch.arange(self.graph.num_nodes, device="cpu", dtype=torch.long)

        input_nodes = torch.as_tensor(input_nodes, device="cpu")
        if input_nodes.dtype == torch.bool:
            if input_nodes.ndim != 1 or input_nodes.size(0) != self.graph.num_nodes:
                raiseError("Boolean mask must have shape [N]")
            return input_nodes.nonzero(as_tuple=False).view(-1).to(torch.long)

        if input_nodes.dtype in (torch.int32, torch.int64):
            return input_nodes.to(torch.long)

        raiseError("input_nodes must be LongTensor, BoolTensor, or list of ints.")

    def _resolve_seed_selector(
        self,
        config: SubgraphDataloaderConfig,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Optional[Tensor]:
        r"""
        Seed nodes given by the ``seed_selector`` of the configuration (``'all'``, ``'auto_frac'`` or ``'explicit_list'``); None for all the nodes.

        Args:
            config (SubgraphDataloaderConfig): Subgraph loader configuration.
            generator (torch.Generator, optional): Random generator for ``'auto_frac'``; the first nodes are taken when None (default: ``None``).
        """
        seed_selector = getattr(config, "seed_selector", None)
        if seed_selector is None:
            return None

        selector_type = str(getattr(seed_selector, "type", "all")).strip().lower()
        if selector_type == "all":
            return None

        if selector_type == "auto_frac":
            frac = getattr(seed_selector, "frac", None)
            if frac is None:
                raiseError("seed_selector.type='auto_frac' requires 'frac'.")
            frac = float(frac)
            if frac <= 0.0 or frac > 1.0:
                raiseError("seed_selector.frac must be in (0, 1].")
            n = int(self.graph.num_nodes)
            k = max(1, int(round(frac * n)))
            if generator is None:
                # deterministic minimal fallback when shuffle=False
                return torch.arange(k, dtype=torch.long, device="cpu")
            return torch.randperm(n, generator=generator, device="cpu")[:k].to(torch.long)

        if selector_type == "explicit_list":
            nodes_path = getattr(seed_selector, "nodes_path", None)
            if nodes_path in (None, ""):
                raiseError("seed_selector.type='explicit_list' requires 'nodes_path'.")
            path = Path(str(nodes_path))
            if not path.exists():
                raiseError(f"seed_selector.nodes_path not found: {path}")

            if path.suffix.lower() == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    node_ids = json.load(f)
            else:
                with open(path, "r", encoding="utf-8") as f:
                    node_ids = [int(line.strip()) for line in f if line.strip()]
            if len(node_ids) == 0:
                raiseError(f"seed_selector.nodes_path is empty: {path}")
            return torch.as_tensor(node_ids, dtype=torch.long, device="cpu")

        raiseError(
            f"Invalid seed_selector.type='{selector_type}'. "
            "Allowed values: 'all', 'auto_frac', 'explicit_list'."
        )
