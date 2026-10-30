"""UMA integration for prepared graphs and energy/force training.

The adapter keeps the supplied backbone, head and Parameter objects. It wraps
each block's edgewise/atomwise modules, so state_dict names acquire wrapper
prefixes: load native weights before installing the adapter. Shared routing
state permits one synchronous forward/backward at a time per backbone.

The MOLE interval/projection and edge-chunk code is adapted from Meta's
MIT-licensed fairchem UMA implementation. Copyright (c) Meta Platforms, Inc.
and affiliates. Upstream: https://github.com/facebookresearch/fairchem
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from importlib.metadata import PackageNotFoundError, version
import inspect
import math
from pathlib import Path
import types
from typing import Callable, Iterator, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from ..autograd import grad
from ..checkpoint import normalize_mode
from ..selective import selective_higher_order_checkpoint_module


FEATURE_COLUMNS = (
    "bias", "num_graphs", "num_atoms", "num_edges",
    "sum_atoms_squared", "sum_edges_squared", "sum_atoms_edges",
)
_WEIGHT_CACHE: ContextVar[dict | None] = ContextVar("mica_uma_weight_cache", default=None)


def _mode(value: str) -> str:
    return "none" if str(value).lower() in {"m0", "none"} else normalize_mode(value)


@contextmanager
def _weight_cache() -> Iterator[None]:
    cache: dict = {}
    token = _WEIGHT_CACHE.set(cache)
    try:
        yield
    finally:
        cache.clear()
        _WEIGHT_CACHE.reset(token)


def _tensor_version(value: torch.Tensor) -> int | None:
    return None if value.is_inference() else value._version


def _mixed_weights(module: nn.Module) -> torch.Tensor:
    coefficient = module.global_mole_tensors.expert_mixing_coefficients
    weights = module.weights
    cache = _WEIGHT_CACHE.get()
    key = (
        module, coefficient, weights, torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(), coefficient.requires_grad,
        weights.requires_grad, _tensor_version(coefficient), _tensor_version(weights),
    )
    if cache is not None and key in cache:
        return cache[key]
    with torch.autocast(device_type=weights.device.type, enabled=False):
        mixed = torch.einsum("eoi, be->boi", weights, coefficient)
    if cache is not None:
        cache[key] = mixed
    return mixed


def _linear_2d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    if x.ndim <= 2:
        return F.linear(x, weight, bias)
    rows = math.prod(x.shape[:-1])
    return F.linear(x.reshape(rows, x.shape[-1]), weight, bias).reshape(*x.shape[:-1], weight.shape[0])


def _mole_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    weights = _mixed_weights(self)
    globals_ = self.global_mole_tensors
    starts = [0] + torch.cumsum(globals_.mole_sizes, dim=0).tolist()
    chunk_start = globals_.ac_start_idx
    chunk_end = chunk_start + x.shape[0]
    pieces = []
    for index, (system_start, system_end) in enumerate(zip(starts, starts[1:])):
        start, end = max(chunk_start, system_start), min(chunk_end, system_end)
        # Preserve upstream's inclusive intersection, including zero-size slices.
        if start <= end:
            pieces.append(_linear_2d(x[start - chunk_start:end - chunk_start], weights[index], self.bias))
    output = torch.cat(pieces, dim=0)
    if output.shape[0] != x.shape[0]:
        raise RuntimeError("UMA MOLE structure intervals do not match the input")
    return output


def _region_forward(self, *args, _mica_mole_coefficients=None, **kwargs):
    original = self.__dict__["_mica_mole_original_forward"]
    if _mica_mole_coefficients is None:
        return original(*args, **kwargs)
    globals_ = self.__dict__["_mica_mole_globals"]
    if len(globals_) != len(_mica_mole_coefficients):
        raise ValueError("UMA routing coefficient count changed")
    previous = tuple(g.expert_mixing_coefficients for g in globals_)
    try:
        for g, coefficient in zip(globals_, _mica_mole_coefficients):
            g.expert_mixing_coefficients = coefficient
        return original(*args, **kwargs)
    finally:
        for g, coefficient in zip(globals_, previous):
            g.expert_mixing_coefficients = coefficient


def _routing_inputs(self, args, kwargs):
    if "_mica_mole_coefficients" in kwargs:
        raise TypeError("_mica_mole_coefficients is reserved by the UMA adapter")
    coefficients = tuple(g.expert_mixing_coefficients for g in self.__dict__["_mica_mole_globals"])
    return args, dict(kwargs, _mica_mole_coefficients=coefficients)


def _install_routing(wrapper: nn.Module) -> None:
    region = wrapper.module
    globals_ = []
    for child in region.modules():
        value = getattr(child, "global_mole_tensors", None)
        if value is not None and all(value is not old for old in globals_):
            globals_.append(value)
    if not globals_:
        return
    region.__dict__["_mica_mole_globals"] = tuple(globals_)
    region.__dict__["_mica_mole_original_forward"] = region.forward
    region.forward = types.MethodType(_region_forward, region)
    wrapper.__dict__["_mica_mole_globals"] = tuple(globals_)
    wrapper.register_forward_pre_hook(_routing_inputs, with_kwargs=True, prepend=True)


def _edge_forward(self, x, x_edge, edge_index, wigner, wigner_inv_envelope,
                  total_atoms_across_gp_ranks, node_offset=0):
    # GP is rejected by UMAAdapter.forward; ordinary chunks share only this
    # local forward's mixed weights. Each checkpoint replay gets a fresh cache.
    size = self.__dict__["_mica_edge_chunk_size"]
    count = edge_index.shape[1]
    stride = size or max(count, 1)
    globals_ = self.__dict__["_mica_chunk_globals"]
    previous = tuple(g.ac_start_idx for g in globals_)
    try:
        with _weight_cache():
            output = None
            for start in range(0, max(count, 1), stride):
                end = min(start + stride, count)
                piece = self.forward_chunk(
                    x, x.shape[0], x_edge[start:end], edge_index[:, start:end],
                    wigner[start:end], wigner_inv_envelope[start:end], node_offset, start,
                )
                output = piece if output is None else output + piece
            return output
    finally:
        for g, index in zip(globals_, previous):
            g.ac_start_idx = index


def _source_hash(module_or_type) -> str | None:
    path = inspect.getsourcefile(module_or_type)
    if path is None:
        return None
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


class UMAAdapter(nn.Module):
    """Install M0/M1/M2 regions on an existing, unwrapped UMA backbone.

    Inputs must contain an explicit within-structure graph (otf_graph=False).
    The head must expose the existing energy_block and reduce='sum'/'mean'.
    CPU/CUDA eager gradient-force training with execution_mode='general' is
    supported; graph parallel,
    direct-force/stress heads, inference-mode and overlapping uses are not.
    2-D MOLE projection and within-forward weight reuse apply to every mode.
    edge_chunk_size=0 disables splitting; it does not enable native checkpointing.
    """

    def __init__(self, backbone: nn.Module, head: nn.Module, mode: str = "M2",
                 region_modes: Mapping[str, str] | None = None, edge_chunk_size: int = 2048):
        super().__init__()
        # Import optional fairchem only when constructing a UMA adapter.
        from fairchem.core.models.uma.nn.execution_backends import ExecutionBackend
        from fairchem.core.models.uma.nn.mole import MOLE, MOLEDGL
        from fairchem.core.models.uma.outputs import compute_energy
        from fairchem.core.common import gp_utils

        if isinstance(edge_chunk_size, bool) or int(edge_chunk_size) != edge_chunk_size or edge_chunk_size < 0:
            raise ValueError("edge_chunk_size must be a nonnegative integer")
        if getattr(backbone, "otf_graph", True):
            raise ValueError("UMAAdapter requires otf_graph=False and a prepared graph batch")
        if getattr(backbone, "_mica_uma_adapter_installed", False):
            raise ValueError("This UMA backbone already has an adapter")
        if type(getattr(backbone, "backend", None)) is not ExecutionBackend or any(
            hasattr(child, "backend") and type(child.backend) is not ExecutionBackend
            for child in backbone.modules()
        ):
            raise ValueError("UMAAdapter requires execution_mode='general' throughout the backbone")
        if not hasattr(backbone, "blocks") or not len(backbone.blocks):
            raise TypeError("UMA backbone must expose nonempty blocks")
        if not hasattr(head, "energy_block") or getattr(head, "reduce", None) not in {"sum", "mean"}:
            raise TypeError("UMA head must expose energy_block and reduce='sum'/'mean'")
        config = getattr(backbone, "regress_config", None)
        if config is None or config.direct_forces or config.stress or config.hessian:
            raise ValueError("UMAAdapter supports gradient forces without stress/Hessian")
        if gp_utils.initialized():
            raise ValueError("UMAAdapter supports a single process without graph parallel")
        if any(isinstance(child, MOLEDGL) for child in backbone.modules()):
            raise ValueError("UMAAdapter requires the PyTorch MOLE implementation")
        names = {}
        for index, block in enumerate(backbone.blocks):
            for family, attribute in (("edgewise_span", "edge_wise"), ("atomwise_span", "atom_wise")):
                raw = getattr(block, attribute, None)
                if not isinstance(raw, nn.Module) or hasattr(raw, "region") or "_mica_mole_globals" in raw.__dict__:
                    raise TypeError(f"UMA block {index}.{attribute} must be an unwrapped module")
                if attribute == "edge_wise" and not callable(getattr(raw, "forward_chunk", None)):
                    raise TypeError("UMA edgewise module must expose forward_chunk")
                if getattr(raw, "activation_checkpoint_chunk_size", None) is not None:
                    raise ValueError("Disable upstream activation_checkpointing before installing MICA")
                names[f"uma_layer.{index}.{family}"] = family
        default = _mode(mode)
        overrides = dict(region_modes or {})
        if set(overrides) - names.keys():
            raise ValueError(f"Unknown UMA regions: {sorted(set(overrides) - names.keys())}")
        policy = {name: _mode(overrides.get(name, default)) for name in names}
        parameters = tuple(dict.fromkeys((*backbone.parameters(), *head.parameters())))
        self.backbone, self.head = backbone, head
        self.edge_chunk_size = int(edge_chunk_size)
        self.regions: dict[str, nn.Module] = {}
        self.region_families = names
        self._policy = policy
        self.__dict__["_compute_energy"] = compute_energy
        self.__dict__["_gp_initialized"] = gp_utils.initialized
        self.__dict__["_mole_type"] = MOLE
        for child in backbone.modules():
            if type(child) is MOLE:
                child.forward = types.MethodType(_mole_forward, child)
        for index, block in enumerate(backbone.blocks):
            edge = block.edge_wise
            globals_ = []
            for child in edge.modules():
                value = getattr(child, "global_mole_tensors", None)
                if value is not None and all(value is not old for old in globals_):
                    globals_.append(value)
            edge.__dict__["_mica_chunk_globals"] = tuple(globals_)
            edge.__dict__["_mica_edge_chunk_size"] = self.edge_chunk_size
            edge.forward = types.MethodType(_edge_forward, edge)
            for family, attribute in (("edgewise_span", "edge_wise"), ("atomwise_span", "atom_wise")):
                wrapper = selective_higher_order_checkpoint_module(
                    getattr(block, attribute), family_name=family, block_idx=index,
                    checkpoint_mode=self._checkpoint_mode,
                )
                _install_routing(wrapper)
                setattr(block, attribute, wrapper)
                self.regions[f"uma_layer.{index}.{family}"] = wrapper
        backbone.__dict__["_mica_uma_adapter_installed"] = True
        if set(parameters) != set(self.parameters()):
            raise RuntimeError("UMA adapter unexpectedly changed Parameter identities")

    def _checkpoint_mode(self, family: str, block: int | None) -> str:
        return self._policy[f"uma_layer.{block}.{family}"]

    @property
    def policy(self) -> dict[str, str]:
        names = {"none": "M0", "ho_only": "M1", "full": "M2"}
        return {name: names[value] for name, value in self._policy.items()}

    def set_policy(self, region_modes: Mapping[str, str]) -> None:
        """Update named regions between completed training steps."""
        unknown = set(region_modes) - self.regions.keys()
        if unknown:
            raise ValueError(f"Unknown UMA regions: {sorted(unknown)}")
        self._policy.update({name: _mode(value) for name, value in region_modes.items()})

    def forward(self, batch) -> dict[str, torch.Tensor]:
        if torch.is_inference_mode_enabled():
            raise RuntimeError("UMA energy-gradient forces require inference_mode=False")
        if self.__dict__["_gp_initialized"]():
            raise ValueError("UMAAdapter does not support graph parallel")
        with torch.enable_grad():
            batch["pos"].requires_grad_(True)
            embedding = self.backbone(batch)
            energy, energy_part = self.__dict__["_compute_energy"](
                embedding, self.head.energy_block, batch["batch"], len(batch["natoms"]),
                natoms=batch["natoms"], reduce=self.head.reduce,
            )
            forces = -grad(energy_part.sum(), inputs=batch["pos"], create_graph=self.training)[0]
        return {"energy": energy, "forces": forces}

    def features(self, batch) -> dict[str, float]:
        """Prepared-graph features; validation and host transfers happen here.

        Call before timing/training. The graph must not contain cross-system
        edges. Edge order must be grouped by structure, as required by MOLE.
        """
        atoms = batch["natoms"].detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        assignment = batch["batch"].detach().to(device="cpu", dtype=torch.int64)
        edge = batch["edge_index"].detach().to(device="cpu", dtype=torch.int64)
        if atoms.numel() == 0 or bool((atoms <= 0).any()) or assignment.ndim != 1:
            raise ValueError("UMA batches require positive atom counts and one-dimensional batch indices")
        expected = torch.arange(len(atoms)).repeat_interleave(atoms)
        if not torch.equal(assignment, expected):
            raise ValueError("UMA atoms must be grouped by structure and agree with natoms")
        if edge.ndim != 2 or edge.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, num_edges]")
        if edge.numel() and (int(edge.min()) < 0 or int(edge.max()) >= assignment.numel()):
            raise ValueError("edge_index contains an out-of-range atom")
        source, target = assignment[edge[0]], assignment[edge[1]]
        if not torch.equal(source, target):
            raise ValueError("UMA graph edges cannot connect different structures")
        if target.numel() > 1 and bool((target[1:] < target[:-1]).any()):
            raise ValueError("UMA graph edges must be grouped by structure")
        edges = torch.bincount(target, minlength=len(atoms))
        if not torch.equal(batch["nedges"].detach().cpu().reshape(-1).long(), edges):
            raise ValueError("nedges does not agree with the prepared graph")
        values = (1, len(atoms), int(atoms.sum()), int(edges.sum()),
                  int((atoms * atoms).sum()), int((edges * edges).sum()), int((atoms * edges).sum()))
        return dict(zip(FEATURE_COLUMNS, map(float, values)))

    @contextmanager
    def observe_regions(self, callback: Callable) -> Iterator[None]:
        """Run callback(name, wrapper, args, kwargs) at each region boundary.

        Hooks run after routing inputs have been exposed, before the region
        executes. A local calibration callback must restore RNG/global state
        and must not retain inputs or modify live parameters. Nothing is stored
        by this context manager; hooks are removed even if a callback fails.
        """
        handles = []
        try:
            for name, wrapper in self.regions.items():
                def observe(module, args, kwargs, name=name):
                    callback(name, module, args, kwargs)
                handles.append(wrapper.register_forward_pre_hook(observe, with_kwargs=True))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def clear_runtime_state(self) -> None:
        """Release state after a completed step; never call during a live graph.

        Local region observers must clean their own replay wrappers instead.
        UMA's shared routing object otherwise retains the last coefficient graph.
        """
        for wrapper in self.regions.values():
            wrapper.region.clear_runtime_state()
        seen = set()
        for child in self.backbone.modules():
            globals_ = getattr(child, "global_mole_tensors", None)
            if globals_ is not None and id(globals_) not in seen:
                globals_.expert_mixing_coefficients = None
                globals_.ac_start_idx = 0
                seen.add(id(globals_))

    def configuration_identity(self) -> dict:
        """Stable architecture/implementation identity, excluding weight values."""
        try:
            fairchem_version = version("fairchem-core")
        except PackageNotFoundError:
            fairchem_version = None
        attributes = (
            "num_layers", "num_experts", "lmax", "mmax", "sphere_channels", "hidden_channels",
            "cutoff", "max_neighbors", "otf_graph", "use_quaternion_wigner", "always_use_pbc",
            "use_composition_embedding", "composition_dropout", "model_version", "mole_type",
            "use_dataset_embedding", "grid_resolution",
        )
        architecture = {name: getattr(self.backbone, name, None) for name in attributes}
        dropout = {}
        for name, module in self.named_modules():
            if type(module).__module__.endswith(".dropout"):
                dropout[name] = {
                    key: getattr(module, key) for key in ("p", "inplace", "drop_prob", "drop_graph")
                    if hasattr(module, key)
                }
        upstream_root = Path(inspect.getsourcefile(self.__dict__["_mole_type"])).parent.parent
        upstream_hash = hashlib.sha256()
        for source in sorted(upstream_root.rglob("*.py")):
            upstream_hash.update(str(source.relative_to(upstream_root)).encode())
            upstream_hash.update(source.read_bytes())
        return {
            "adapter": "uma-v1", "torch": torch.__version__, "fairchem_version": fairchem_version,
            "backbone_class": f"{type(self.backbone).__module__}.{type(self.backbone).__qualname__}",
            "backbone_source_sha256": _source_hash(type(self.backbone)),
            "mole_source_sha256": _source_hash(self.__dict__["_mole_type"]),
            "uma_source_tree_sha256": upstream_hash.hexdigest(),
            "head_source_sha256": _source_hash(type(self.head)),
            "adapter_source_sha256": _source_hash(UMAAdapter),
            "architecture": architecture, "head_reduce": self.head.reduce,
            "backend": f"{type(self.backbone.backend).__module__}.{type(self.backbone.backend).__qualname__}",
            "dropout": dropout,
            "edge_chunk_size": self.edge_chunk_size, "regions": self.region_families.copy(),
            "features": list(FEATURE_COLUMNS),
            "module_types": {name: f"{type(value).__module__}.{type(value).__qualname__}"
                             for name, value in self.named_modules()},
            "parameters": {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                                  "requires_grad": value.requires_grad}
                           for name, value in self.named_parameters()},
            # Include nonpersistent grid/rotation tables as well as saved buffers.
            # General UMA has no batch-dependent tensors registered as buffers.
            "buffers": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                        for name, value in self.named_buffers()},
        }
