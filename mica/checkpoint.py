"""M1/M2 checkpoint execution for gradients of gradients."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal
from weakref import ref

import torch
from torch import nn
from torch.utils._pytree import tree_flatten, tree_unflatten

from ._grad_demand import input_needed, requested_grad_inputs
from ._joint_backward import capture_forward_cotangents


def _differentiate_first_grads(region, generation, forward_outputs,
                               first_grads, targets, seeds, *, retain_graph=None):
    """Shared M1/M2 final differentiation; only the Forward graph source differs."""
    create_graph = torch.is_grad_enabled()
    if create_graph or not region.joint_backward:
        values = torch.autograd.grad(first_grads, targets, grad_outputs=seeds,
                                     create_graph=create_graph, retain_graph=retain_graph,
                                     allow_unused=True)
        return values, False
    with capture_forward_cotangents(forward_outputs, generation=generation) as deferred:
        values = torch.autograd.grad(first_grads, targets, grad_outputs=seeds,
                                     create_graph=False, retain_graph=retain_graph,
                                     allow_unused=True)
    if deferred.empty:
        return values, False
    region._pending_forward_cotangents.append(deferred)
    return values, True



@dataclass
class HigherOrderRuntimeState:
    output_grad_fn_owners: dict[Any, Any] = field(default_factory=dict)


_RUNTIME_STATE = HigherOrderRuntimeState()

CheckpointMode = Literal["full", "ho_only"]
PublicCheckpointMode = Literal["M1", "M2", "m1", "m2", "mode1", "mode2", "full", "ho_only"]


def _assert_m2_autocast_disabled() -> None:
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        # Keep this guard active under python -O as well.
        raise AssertionError(
            "M2 checkpoint does not support active CPU/CUDA autocast: "
            "autocast state is not saved for recomputation. "
            "Disable autocast for both forward and backward."
        )


def normalize_mode(mode: str) -> CheckpointMode:
    normalized = str(mode).strip().lower()
    if normalized in {"m1", "mode1", "mode_1", "ho_only", "ho-only"}:
        return "ho_only"
    if normalized in {"m2", "mode2", "mode_2", "full"}:
        return "full"
    raise ValueError(f"unsupported MICA checkpoint mode: {mode!r}")


@dataclass
class RegionRuntimeState:
    grad_in_forward: bool = False
    last_inputs: tuple[torch.Tensor, ...] = ()
    last_input_requires_grad: tuple[bool, ...] = ()
    cpu_rng_state: torch.Tensor | None = None
    cuda_rng_state: torch.Tensor | None = None
    cuda_device: torch.device | None = None


def _flatten_output_structure(
    output: Any,
) -> tuple[tuple[torch.Tensor, ...], Any, tuple[bool, ...], tuple[Any, ...]]:
    flat_values, spec = tree_flatten(output)
    tensors: list[torch.Tensor] = []
    static_values: list[Any] = []
    leaf_is_tensor: list[bool] = []
    for value in flat_values:
        if torch.is_tensor(value):
            tensors.append(value)
            leaf_is_tensor.append(True)
        else:
            static_values.append(value)
            leaf_is_tensor.append(False)
    if not tensors:
        raise NotImplementedError("higher_order wrapper expects at least one tensor output")
    return tuple(tensors), spec, tuple(leaf_is_tensor), tuple(static_values)


def _pack_tensors(values: tuple[torch.Tensor, ...]) -> Any:
    if len(values) == 1:
        return values[0]
    return tuple(values)


def _normalize_tensor_tuple(value: Any) -> tuple[torch.Tensor, ...]:
    if torch.is_tensor(value):
        return (value,)
    return tuple(value)


def _normalize_grad_input_tuple(value: Any) -> tuple[torch.Tensor | None, ...]:
    if torch.is_tensor(value) or value is None:
        return (value,)
    return tuple(value)


def _restore_proxy_grad_inputs(
    values: Any,
    is_none: tuple[bool, ...],
    input_count: int,
) -> tuple[torch.Tensor | None, ...]:
    """Restore omitted first-gradient slots without changing their ordering."""
    if len(is_none) != input_count:
        raise RuntimeError("higher_order checkpoint internal error: proxy grad-input metadata is inconsistent")
    active = () if all(is_none) else _normalize_tensor_tuple(values)
    expected = sum(not missing for missing in is_none)
    if len(active) < expected:
        raise RuntimeError("higher_order checkpoint internal error: missing proxy grad input")
    if len(active) > expected:
        raise RuntimeError("higher_order checkpoint internal error: extra proxy grad inputs")
    active_iter = iter(active)
    return tuple(None if missing else next(active_iter) for missing in is_none)


def _restore_output_structure(
    values: Any,
    spec: Any,
    leaf_is_tensor: tuple[bool, ...],
    static_values: tuple[Any, ...],
) -> Any:
    tensor_values = _normalize_tensor_tuple(values)
    flat_values: list[Any] = []
    tensor_index = 0
    static_index = 0
    for is_tensor in leaf_is_tensor:
        if is_tensor:
            if tensor_index >= len(tensor_values):
                raise RuntimeError("higher_order checkpoint internal error: missing tensor output leaf")
            flat_values.append(tensor_values[tensor_index])
            tensor_index += 1
        else:
            if static_index >= len(static_values):
                raise RuntimeError("higher_order checkpoint internal error: missing static output leaf")
            flat_values.append(static_values[static_index])
            static_index += 1
    if tensor_index != len(tensor_values):
        raise RuntimeError("higher_order checkpoint internal error: extra tensor output leaves")
    if static_index != len(static_values):
        raise RuntimeError("higher_order checkpoint internal error: extra static output leaves")
    return tree_unflatten(flat_values, spec)


def _materialize_optional_grad_outputs(
    grad_outputs: tuple[torch.Tensor | None, ...],
    output_examples: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    normalized: list[torch.Tensor] = []
    for grad_output, example in zip(grad_outputs, output_examples, strict=True):
        if grad_output is None:
            normalized.append(torch.zeros_like(example))
        else:
            normalized.append(grad_output)
    return tuple(normalized)


def _is_inactive_grad_output(grad_output: torch.Tensor | None) -> bool:
    return grad_output is None


def _select_vjp_outputs(
    outputs: tuple[torch.Tensor, ...],
    grad_outputs: tuple[torch.Tensor | None, ...],
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    differentiable_outputs: list[torch.Tensor] = []
    differentiable_grad_outputs: list[torch.Tensor] = []
    for output, grad_output in zip(outputs, grad_outputs, strict=True):
        if not output.requires_grad or _is_inactive_grad_output(grad_output):
            continue
        differentiable_outputs.append(output)
        differentiable_grad_outputs.append(grad_output)
    return tuple(differentiable_outputs), tuple(differentiable_grad_outputs)


def _find_first_cuda_device(values: tuple[torch.Tensor | None, ...]) -> torch.device | None:
    for value in values:
        if torch.is_tensor(value) and value.is_cuda:
            return value.device
    return None


def _flatten_call_inputs(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[torch.Tensor, ...], Any, tuple[bool, ...], tuple[Any, ...]]:
    flat_values, spec = tree_flatten((args, kwargs))
    tensor_inputs: list[torch.Tensor] = []
    static_inputs: list[Any] = []
    leaf_is_tensor: list[bool] = []
    for value in flat_values:
        if torch.is_tensor(value):
            tensor_inputs.append(value)
            leaf_is_tensor.append(True)
        else:
            static_inputs.append(value)
            leaf_is_tensor.append(False)
    if not tensor_inputs:
        raise NotImplementedError("higher_order wrapper expects at least one tensor input")
    devices = {value.device for value in tensor_inputs if value.is_cuda}
    if len(devices) > 1:
        raise NotImplementedError("multiple CUDA devices are not supported yet")
    return tuple(tensor_inputs), spec, tuple(leaf_is_tensor), tuple(static_inputs)


def _rebuild_call_inputs(
    spec: Any,
    leaf_is_tensor: tuple[bool, ...],
    static_inputs: tuple[Any, ...],
    tensor_inputs: tuple[torch.Tensor, ...],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    flat_values: list[Any] = []
    tensor_index = 0
    static_index = 0
    for is_tensor in leaf_is_tensor:
        if is_tensor:
            if tensor_index >= len(tensor_inputs):
                raise RuntimeError("higher_order checkpoint internal error: missing tensor input leaf")
            flat_values.append(tensor_inputs[tensor_index])
            tensor_index += 1
        else:
            if static_index >= len(static_inputs):
                raise RuntimeError("higher_order checkpoint internal error: missing static input leaf")
            flat_values.append(static_inputs[static_index])
            static_index += 1
    if tensor_index != len(tensor_inputs):
        raise RuntimeError("higher_order checkpoint internal error: extra tensor input leaves")
    if static_index != len(static_inputs):
        raise RuntimeError("higher_order checkpoint internal error: extra static input leaves")
    rebuilt_args, rebuilt_kwargs = tree_unflatten(flat_values, spec)
    return rebuilt_args, rebuilt_kwargs


def _collect_grad_targets(
    layer_inputs: tuple[torch.Tensor, ...],
    grad_outputs: tuple[torch.Tensor | None, ...],
    params: tuple[torch.Tensor, ...],
) -> tuple[list[torch.Tensor], list[tuple[str, int]]]:
    grad_targets: list[torch.Tensor] = []
    restore_spec: list[tuple[str, int]] = []
    for index, layer_input in enumerate(layer_inputs):
        if layer_input.requires_grad:
            grad_targets.append(layer_input)
            restore_spec.append(("input", index))
    for index, grad_output in enumerate(grad_outputs):
        if grad_output is not None and grad_output.requires_grad:
            grad_targets.append(grad_output)
            restore_spec.append(("grad_out", index))
    for index, param in enumerate(params):
        if param.requires_grad:
            grad_targets.append(param)
            restore_spec.append(("param", index))
    return grad_targets, restore_spec


def _restore_grad_targets(
    restore_spec: list[tuple[str, int]],
    grad_values: tuple[torch.Tensor | None, ...],
    input_count: int,
    grad_output_count: int,
    param_count: int,
) -> tuple[tuple[torch.Tensor | None, ...], tuple[torch.Tensor | None, ...], tuple[torch.Tensor | None, ...]]:
    grad_input_values: dict[int, torch.Tensor | None] = {}
    grad_output_values: dict[int, torch.Tensor | None] = {}
    param_values: dict[int, torch.Tensor | None] = {}
    for spec, grad_value in zip(restore_spec, grad_values, strict=True):
        kind, index = spec
        if kind == "input":
            grad_input_values[index] = grad_value
        elif kind == "grad_out":
            grad_output_values[index] = grad_value
        else:
            param_values[index] = grad_value
    grad_inputs = tuple(grad_input_values.get(index) for index in range(input_count))
    grad_outputs = tuple(grad_output_values.get(index) for index in range(grad_output_count))
    grad_params = tuple(param_values.get(index) for index in range(param_count))
    return grad_inputs, grad_outputs, grad_params


@contextmanager
def _restore_region_rng(region: "HigherOrderCheckpointModule"):
    cpu_state = torch.random.get_rng_state()
    cuda_state = None
    try:
        if region.runtime_state.cpu_rng_state is not None:
            torch.random.set_rng_state(region.runtime_state.cpu_rng_state)
        if region.runtime_state.cuda_rng_state is not None and region.runtime_state.cuda_device is not None:
            device = region.runtime_state.cuda_device
            cuda_state = torch.cuda.get_rng_state(device)
            torch.cuda.set_rng_state(region.runtime_state.cuda_rng_state, device)
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None and region.runtime_state.cuda_device is not None:
            device = region.runtime_state.cuda_device
            torch.cuda.set_rng_state(cuda_state, device)


class _HigherOrderPreBackward(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        region: "HigherOrderCheckpointModule",
        forward_generation: int,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        ctx.region = region
        ctx.forward_generation = forward_generation
        return tensor

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[None, None, torch.Tensor]:
        region = ctx.region
        region._validate_forward_generation(
            ctx.forward_generation,
            callsite="_HigherOrderPreBackward.backward",
        )
        if torch.is_grad_enabled() and not region.runtime_state.grad_in_forward:
            raise RuntimeError(
                "higher_order checkpoint outputs do not support torch.autograd.grad(..., create_graph=True) "
                "directly; use higher_order_grad(...) instead"
            )
        return None, None, grad


class _HigherOrderLocalGradProxy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        region: "HigherOrderCheckpointModule",
        forward_generation: int,
        input_count: int,
        output_count: int,
        grad_output_is_none: tuple[bool, ...],
        backward_anchor: torch.Tensor,
        *tensors: torch.Tensor,
    ) -> Any:
        saved_inputs = tuple(tensors[:input_count])
        materialized_grad_outputs = tuple(tensors[input_count : input_count + output_count])
        params = tuple(tensors[input_count + output_count :])
        ctx.region = region
        ctx.forward_generation = forward_generation
        ctx.input_count = input_count
        ctx.output_count = output_count
        ctx.param_count = len(params)
        ctx.grad_output_is_none = tuple(bool(value) for value in grad_output_is_none)
        ctx.anchor_device = backward_anchor.device
        ctx.anchor_dtype = backward_anchor.dtype
        # Decide on the original boundary graph, before rebuilding detached
        # local inputs. Reuse this selection when reconstructing first gradients.
        ctx.first_backward_input_indices = tuple(
            index for index, value in enumerate(saved_inputs) if input_needed(value)
        )
        ctx.save_for_backward(*saved_inputs, *params)
        grad_outputs = tuple(
            None if is_none else grad_output
            for grad_output, is_none in zip(materialized_grad_outputs, ctx.grad_output_is_none, strict=True)
        )
        ctx.saved_grad_outputs = tuple(
            grad_output.detach() if torch.is_tensor(grad_output) else None for grad_output in grad_outputs
        )
        ctx.saved_grad_output_requires_grad = tuple(
            bool(grad_output.requires_grad) if torch.is_tensor(grad_output) else False for grad_output in grad_outputs
        )
        _remat_y, grad_inputs = region._rebuild_forward_and_grad(
            grad_outputs=grad_outputs,
            create_graph=False,
            first_backward_input_indices=ctx.first_backward_input_indices,
        )
        grad_inputs_tuple = _normalize_grad_input_tuple(grad_inputs)
        ctx.grad_input_is_none = tuple(grad_input is None for grad_input in grad_inputs_tuple)
        active_grad_inputs = tuple(grad_input for grad_input in grad_inputs_tuple if grad_input is not None)
        region._last_proxy_grad_input_is_none = ctx.grad_input_is_none
        if not active_grad_inputs:
            return saved_inputs[0].new_zeros((0,))
        return _pack_tensors(active_grad_inputs)

    @staticmethod
    def backward(ctx, *grad_grad_inputs: torch.Tensor | None) -> tuple[Any, ...]:
        region = ctx.region
        region._validate_forward_generation(
            ctx.forward_generation,
            callsite="_HigherOrderLocalGradProxy.backward",
        )
        saved_grad_outputs = tuple(
            grad_output.detach().requires_grad_(requires_grad)
            if grad_output is not None
            else None
            for grad_output, requires_grad in zip(
                ctx.saved_grad_outputs,
                ctx.saved_grad_output_requires_grad,
                strict=True,
            )
        )
        _remat_y, remat_grad_inputs = region._rebuild_forward_and_grad(
            grad_outputs=saved_grad_outputs,
            create_graph=True,
            first_backward_input_indices=ctx.first_backward_input_indices,
        )
        remat_grad_inputs_tuple = _normalize_grad_input_tuple(remat_grad_inputs)
        assert region._last_remat_inputs
        params = tuple(region.module.parameters())
        grad_targets, restore_spec = _collect_grad_targets(region._last_remat_inputs, saved_grad_outputs, params)
        active_remat_grad_inputs = tuple(
            remat_grad_input
            for remat_grad_input, is_none in zip(remat_grad_inputs_tuple, ctx.grad_input_is_none, strict=True)
            if not is_none
        )
        differentiable_grad_inputs: list[torch.Tensor] = []
        differentiable_grad_outputs: list[torch.Tensor | None] = []
        for remat_grad_input, grad_grad_input in zip(active_remat_grad_inputs, grad_grad_inputs, strict=True):
            if remat_grad_input is None or not remat_grad_input.requires_grad:
                continue
            differentiable_grad_inputs.append(remat_grad_input)
            differentiable_grad_outputs.append(grad_grad_input)
        has_deferred = False
        if differentiable_grad_inputs:
            flat_forward, _, _, _ = _flatten_output_structure(_remat_y)
            grad_values, has_deferred = _differentiate_first_grads(
                region, ctx.forward_generation, flat_forward,
                tuple(differentiable_grad_inputs), grad_targets,
                tuple(differentiable_grad_outputs),
            )
        else:
            grad_values = tuple(None for _ in grad_targets)
        grad_inputs, grad_grad_outputs, grad_params = _restore_grad_targets(
            restore_spec,
            grad_values,
            ctx.input_count,
            ctx.output_count,
            ctx.param_count,
        )
        anchor_grad = (torch.empty(0, device=ctx.anchor_device, dtype=ctx.anchor_dtype)
                       if has_deferred else None)
        return (None, None, None, None, None, anchor_grad, *grad_inputs, *grad_grad_outputs, *grad_params)


class _HigherOrderLayerFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        region: "HigherOrderCheckpointModule",
        forward_generation: int,
        input_count: int,
        *inputs_and_params: torch.Tensor,
    ) -> Any:
        ctx.set_materialize_grads(False)
        tensor_inputs = tuple(inputs_and_params[:input_count])
        params = tuple(inputs_and_params[input_count:])
        ctx.region = region
        ctx.forward_generation = forward_generation
        ctx.input_count = input_count
        ctx.param_count = len(params)
        ctx.save_for_backward(*tensor_inputs)
        region._capture_runtime_inputs(tensor_inputs)
        with torch.no_grad():
            output = region._call_with_rebuilt_inputs(region.module, tensor_inputs)
        flat_outputs, spec, leaf_is_tensor, static_leaves = _flatten_output_structure(output)
        region._last_output_spec = spec
        region._last_output_leaf_is_tensor = leaf_is_tensor
        region._last_static_output_leaves = static_leaves
        region._last_output_examples = tuple(value.detach() for value in flat_outputs)
        anchor = torch.empty(0, device=flat_outputs[0].device, dtype=torch.float32)
        return (*flat_outputs, anchor)

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None) -> tuple[Any, ...]:
        region = ctx.region
        grad_outputs = grad_outputs[:-1]
        region._validate_forward_generation(
            ctx.forward_generation,
            callsite="_HigherOrderLayerFunction.backward",
        )
        saved_inputs = tuple(ctx.saved_tensors)
        if region.runtime_state.grad_in_forward:
            params = tuple(region.module.parameters())
            materialized_grad_outputs = _materialize_optional_grad_outputs(grad_outputs, region._last_output_examples)
            grad_inputs = _HigherOrderLocalGradProxy.apply(
                region,
                ctx.forward_generation,
                ctx.input_count,
                len(grad_outputs),
                tuple(_is_inactive_grad_output(grad_output) for grad_output in grad_outputs),
                region._last_backward_anchor,
                *saved_inputs,
                *materialized_grad_outputs,
                *params,
            )
            grad_inputs_tuple = _restore_proxy_grad_inputs(
                grad_inputs, region._last_proxy_grad_input_is_none, ctx.input_count,
            )
            return (None, None, None, *grad_inputs_tuple, *([None] * ctx.param_count))

        if all(value is None for value in grad_outputs) and not region._pending_forward_cotangents:
            return (None, None, None, *([None] * (ctx.input_count + ctx.param_count)))

        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            remat_y = region._rebuild_forward()
            remat_flat_outputs, _spec, _leaf_is_tensor, _static_leaves = _flatten_output_structure(remat_y)
            assert region._last_remat_inputs
            params = tuple(region.module.parameters())
            differentiable_outputs, differentiable_grad_outputs = _select_vjp_outputs(
                remat_flat_outputs,
                grad_outputs,
            )
            grad_targets, restore_spec = _collect_grad_targets(region._last_remat_inputs, (), params)
            pending = region._pending_forward_cotangents
            for deferred in pending:
                edges, cotangents = deferred.replay(remat_flat_outputs, generation=ctx.forward_generation)
                differentiable_outputs = (*differentiable_outputs, *edges)
                differentiable_grad_outputs = (*differentiable_grad_outputs, *cotangents)
            if differentiable_outputs:
                grad_values = torch.autograd.grad(
                    differentiable_outputs,
                    grad_targets,
                    grad_outputs=differentiable_grad_outputs,
                    create_graph=create_graph,
                    allow_unused=True,
                )
            else:
                grad_values = tuple(None for _ in grad_targets)
            for deferred in pending:
                deferred.clear()
            region._pending_forward_cotangents = []
        grad_inputs, _unused_grad_outputs, grad_params = _restore_grad_targets(
            restore_spec,
            grad_values,
            ctx.input_count,
            0,
            ctx.param_count,
        )
        return (None, None, None, *grad_inputs, *grad_params)


class _HigherOrderOnlyLocalGradProxy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        region: "HigherOrderCheckpointModule",
        forward_generation: int,
        input_count: int,
        output_count: int,
        grad_output_is_none: tuple[bool, ...],
        backward_anchor: torch.Tensor,
        *tensors: torch.Tensor,
    ) -> Any:
        original_inputs = tuple(tensors[:input_count])
        live_inputs = tuple(tensors[input_count : 2 * input_count])
        materialized_grad_outputs = tuple(tensors[2 * input_count : 2 * input_count + output_count])
        params = tuple(tensors[2 * input_count + output_count :])
        ctx.region = region
        ctx.forward_generation = forward_generation
        ctx.input_count = input_count
        ctx.output_count = output_count
        ctx.param_count = len(params)
        ctx.grad_output_is_none = tuple(bool(value) for value in grad_output_is_none)
        ctx.anchor_device = backward_anchor.device
        ctx.anchor_dtype = backward_anchor.dtype
        ctx.first_backward_input_indices = tuple(
            index for index, value in enumerate(original_inputs) if input_needed(value)
        )
        grad_outputs = tuple(
            None if is_none else grad_output
            for grad_output, is_none in zip(materialized_grad_outputs, ctx.grad_output_is_none, strict=True)
        )
        ctx.saved_grad_outputs = tuple(
            grad_output.detach() if torch.is_tensor(grad_output) else None for grad_output in grad_outputs
        )
        ctx.saved_grad_output_requires_grad = tuple(
            bool(grad_output.requires_grad) if torch.is_tensor(grad_output) else False for grad_output in grad_outputs
        )

        differentiable_outputs, differentiable_grad_outputs = _select_vjp_outputs(
            region._last_live_outputs,
            grad_outputs,
        )
        grad_targets, _restore_spec = _collect_grad_targets(live_inputs, (), ())
        selected = set(ctx.first_backward_input_indices)
        pairs = [(target, spec) for target, spec in zip(grad_targets, _restore_spec, strict=True)
                 if spec[1] in selected]
        grad_targets = [target for target, _ in pairs]
        _restore_spec = [spec for _, spec in pairs]
        if differentiable_outputs and grad_targets:
            grad_values = torch.autograd.grad(
                differentiable_outputs,
                grad_targets,
                grad_outputs=differentiable_grad_outputs,
                create_graph=False,
                retain_graph=True,
                allow_unused=True,
            )
        else:
            grad_values = tuple(None for _ in grad_targets)
        grad_inputs, _unused_grad_outputs, _unused_grad_params = _restore_grad_targets(
            _restore_spec,
            grad_values,
            input_count,
            0,
            0,
        )
        ctx.grad_input_is_none = tuple(grad_input is None for grad_input in grad_inputs)
        active_grad_inputs = tuple(grad_input for grad_input in grad_inputs if grad_input is not None)
        region._last_proxy_grad_input_is_none = ctx.grad_input_is_none
        if not active_grad_inputs:
            return original_inputs[0].new_zeros((0,))
        return _pack_tensors(active_grad_inputs)

    @staticmethod
    def backward(ctx, *grad_grad_inputs: torch.Tensor | None) -> tuple[Any, ...]:
        region = ctx.region
        region._validate_forward_generation(
            ctx.forward_generation,
            callsite="_HigherOrderOnlyLocalGradProxy.backward",
        )
        saved_grad_outputs = tuple(
            grad_output.detach().requires_grad_(requires_grad)
            if grad_output is not None
            else None
            for grad_output, requires_grad in zip(
                ctx.saved_grad_outputs,
                ctx.saved_grad_output_requires_grad,
                strict=True,
            )
        )
        saved_inputs = tuple(region._last_live_inputs)
        params = tuple(region.module.parameters())
        differentiable_outputs, differentiable_grad_outputs = _select_vjp_outputs(
            region._last_live_outputs,
            saved_grad_outputs,
        )
        grad_targets, restore_spec = _collect_grad_targets(
            saved_inputs,
            saved_grad_outputs,
            params,
        )
        input_grad_targets, input_restore_spec = _collect_grad_targets(saved_inputs, (), ())
        selected = set(ctx.first_backward_input_indices)
        pairs = [(target, spec) for target, spec in zip(input_grad_targets, input_restore_spec, strict=True)
                 if spec[1] in selected]
        input_grad_targets = [target for target, _ in pairs]
        input_restore_spec = [spec for _, spec in pairs]
        if differentiable_outputs and input_grad_targets:
            raw_first_grad_values = torch.autograd.grad(
                differentiable_outputs,
                input_grad_targets,
                grad_outputs=differentiable_grad_outputs,
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )
            first_grad_values, _unused_grad_outputs, _unused_grad_params = _restore_grad_targets(
                input_restore_spec,
                raw_first_grad_values,
                ctx.input_count,
                0,
                0,
            )
        else:
            first_grad_values = tuple(None for _ in saved_inputs)
        active_first_grad_values = tuple(
            first_grad
            for first_grad, is_none in zip(first_grad_values, ctx.grad_input_is_none, strict=True)
            if not is_none
        )
        differentiable_grad_inputs: list[torch.Tensor] = []
        differentiable_grad_outputs: list[torch.Tensor | None] = []
        for first_grad, grad_grad_input in zip(active_first_grad_values, grad_grad_inputs, strict=True):
            if first_grad is None or not first_grad.requires_grad:
                continue
            differentiable_grad_inputs.append(first_grad)
            differentiable_grad_outputs.append(grad_grad_input)
        has_deferred = False
        if differentiable_grad_inputs:
            grad_values, has_deferred = _differentiate_first_grads(
                region, ctx.forward_generation, region._last_live_outputs,
                tuple(differentiable_grad_inputs), grad_targets,
                tuple(differentiable_grad_outputs), retain_graph=True,
            )
        else:
            grad_values = tuple(None for _ in grad_targets)
        grad_inputs, grad_grad_outputs, grad_params = _restore_grad_targets(
            restore_spec,
            grad_values,
            ctx.input_count,
            ctx.output_count,
            ctx.param_count,
        )
        anchor_grad = (torch.empty(0, device=ctx.anchor_device, dtype=ctx.anchor_dtype)
                       if has_deferred else None)
        return (
            None,
            None,
            None,
            None,
            None,
            anchor_grad,
            *grad_inputs,
            *([None] * ctx.input_count),
            *grad_grad_outputs,
            *grad_params,
        )


class _HigherOrderOnlyLayerFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        region: "HigherOrderCheckpointModule",
        forward_generation: int,
        input_count: int,
        *inputs_and_params: torch.Tensor,
    ) -> Any:
        ctx.set_materialize_grads(False)
        tensor_inputs = tuple(inputs_and_params[:input_count])
        params = tuple(inputs_and_params[input_count:])
        ctx.region = region
        ctx.forward_generation = forward_generation
        ctx.input_count = input_count
        ctx.param_count = len(params)
        ctx.save_for_backward(*tensor_inputs)
        region._capture_runtime_inputs(tensor_inputs)

        # HO-only keeps a live forward graph inside this region, but its
        # boundary inputs must be detached leaf proxies. If we reuse upstream
        # boundary outputs as live inputs, a local autograd.grad for this span
        # re-enters earlier spans and the create_graph pass explodes.
        live_inputs = tuple(value.detach().requires_grad_(value.requires_grad) for value in tensor_inputs)
        with torch.enable_grad():
            output = region._call_with_rebuilt_inputs(region.module, live_inputs)
        flat_outputs, spec, leaf_is_tensor, static_leaves = _flatten_output_structure(output)
        region._last_live_inputs = live_inputs
        region._last_live_outputs = flat_outputs
        region._last_output_spec = spec
        region._last_output_leaf_is_tensor = leaf_is_tensor
        region._last_static_output_leaves = static_leaves
        region._last_output_examples = tuple(value.detach() for value in flat_outputs)
        anchor = torch.empty(0, device=flat_outputs[0].device, dtype=torch.float32)
        return (*tuple(value.detach() for value in flat_outputs), anchor)

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None) -> tuple[Any, ...]:
        region = ctx.region
        grad_outputs = grad_outputs[:-1]  # Private scheduling output.
        region._validate_forward_generation(
            ctx.forward_generation,
            callsite="_HigherOrderOnlyLayerFunction.backward",
        )
        saved_inputs = tuple(ctx.saved_tensors)
        if region.runtime_state.grad_in_forward:
            params = tuple(region.module.parameters())
            materialized_grad_outputs = _materialize_optional_grad_outputs(grad_outputs, region._last_output_examples)
            grad_inputs = _HigherOrderOnlyLocalGradProxy.apply(
                region,
                ctx.forward_generation,
                ctx.input_count,
                len(grad_outputs),
                tuple(_is_inactive_grad_output(grad_output) for grad_output in grad_outputs),
                region._last_backward_anchor,
                *saved_inputs,
                *region._last_live_inputs,
                *materialized_grad_outputs,
                *params,
            )
            grad_inputs_tuple = _restore_proxy_grad_inputs(
                grad_inputs, region._last_proxy_grad_input_is_none, ctx.input_count,
            )
            return (None, None, None, *grad_inputs_tuple, *([None] * ctx.param_count))

        if all(value is None for value in grad_outputs) and not region._pending_forward_cotangents:
            return (None, None, None, *([None] * (ctx.input_count + ctx.param_count)))

        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            differentiable_outputs, differentiable_grad_outputs = _select_vjp_outputs(
                region._last_live_outputs,
                grad_outputs,
            )
            params = tuple(region.module.parameters())
            grad_targets, restore_spec = _collect_grad_targets(region._last_live_inputs, (), params)
            pending = region._pending_forward_cotangents
            for deferred in pending:
                edges, cotangents = deferred.replay(
                    region._last_live_outputs, generation=ctx.forward_generation,
                )
                differentiable_outputs = (*differentiable_outputs, *edges)
                differentiable_grad_outputs = (*differentiable_grad_outputs, *cotangents)
            if differentiable_outputs:
                grad_values = torch.autograd.grad(
                    differentiable_outputs,
                    grad_targets,
                    grad_outputs=differentiable_grad_outputs,
                    create_graph=create_graph,
                    retain_graph=True,
                    allow_unused=True,
                )
            else:
                grad_values = tuple(None for _ in grad_targets)
            for deferred in pending:
                deferred.clear()
            region._pending_forward_cotangents = []
        grad_inputs, _unused_grad_outputs, grad_params = _restore_grad_targets(
            restore_spec,
            grad_values,
            ctx.input_count,
            0,
            ctx.param_count,
        )
        return (None, None, None, *grad_inputs, *grad_params)


class HigherOrderCheckpointModule(nn.Module):
    def __init__(
        self,
        module: nn.Module,
        *,
        mode: PublicCheckpointMode = "full",
        joint_backward: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(joint_backward, bool):
            raise TypeError("joint_backward must be a bool")
        self.module = module
        self.mode: CheckpointMode = normalize_mode(mode)
        self._joint_backward = joint_backward
        self.runtime_state = RegionRuntimeState()
        self._forward_generation = 0
        self._last_remat_inputs: tuple[torch.Tensor, ...] = ()
        self._last_output_spec: Any = None
        self._last_output_leaf_is_tensor: tuple[bool, ...] = ()
        self._last_static_output_leaves: tuple[Any, ...] = ()
        self._last_output_examples: tuple[torch.Tensor, ...] = ()
        self._last_live_inputs: tuple[torch.Tensor, ...] = ()
        self._last_live_outputs: tuple[torch.Tensor, ...] = ()
        self._last_backward_anchor: torch.Tensor | None = None
        self._pending_forward_cotangents: list[Any] = []
        self._registered_output_grad_fns: set[Any] = set()
        self._last_proxy_grad_input_is_none: tuple[bool, ...] = ()
        self._last_input_spec: Any = None
        self._last_input_leaf_is_tensor: tuple[bool, ...] = ()
        self._last_static_input_leaves: tuple[Any, ...] = ()

    @property
    def joint_backward(self) -> bool:
        """Construction-time choice to buffer and merge shared backward work."""
        return self._joint_backward

    def _capture_call_structure(
        self,
        spec: Any,
        leaf_is_tensor: tuple[bool, ...],
        static_leaves: tuple[Any, ...],
    ) -> None:
        self._last_input_spec = spec
        self._last_input_leaf_is_tensor = leaf_is_tensor
        self._last_static_input_leaves = static_leaves

    def _restore_call_inputs(self, tensor_inputs: tuple[torch.Tensor, ...]) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return _rebuild_call_inputs(
            self._last_input_spec,
            self._last_input_leaf_is_tensor,
            self._last_static_input_leaves,
            tensor_inputs,
        )

    def _call_with_rebuilt_inputs(self, module: nn.Module, tensor_inputs: tuple[torch.Tensor, ...]) -> Any:
        rebuilt_args, rebuilt_kwargs = self._restore_call_inputs(tensor_inputs)
        return module(*rebuilt_args, **rebuilt_kwargs)

    def _validate_forward_generation(self, expected_generation: int, *, callsite: str) -> None:
        if expected_generation != self._forward_generation:
            raise RuntimeError(
                f"stale forward state detected in {callsite}: "
                "HigherOrderCheckpointModule supports only a single live graph per wrapper; "
                "the output or gradient you are consuming was produced by an older forward() "
                "that has already been replaced by a newer one"
            )

    def _register_output_owner(self, output: torch.Tensor) -> torch.Tensor:
        wrapped = _HigherOrderPreBackward.apply(self, self._forward_generation, output)
        grad_fn = wrapped.grad_fn
        if grad_fn is not None:
            _RUNTIME_STATE.output_grad_fn_owners[grad_fn] = ref(self)
            self._registered_output_grad_fns.add(grad_fn)
        return wrapped

    def _clear_registered_output_owners(self) -> None:
        for grad_fn in self._registered_output_grad_fns:
            _RUNTIME_STATE.output_grad_fn_owners.pop(grad_fn, None)
        self._registered_output_grad_fns.clear()

    def clear_runtime_state(self) -> None:
        self._clear_registered_output_owners()
        self.runtime_state = RegionRuntimeState()
        self._last_remat_inputs = ()
        self._last_output_spec = None
        self._last_output_leaf_is_tensor = ()
        self._last_static_output_leaves = ()
        self._last_output_examples = ()
        self._last_live_inputs = ()
        self._last_live_outputs = ()
        self._last_backward_anchor = None
        for deferred in self._pending_forward_cotangents:
            deferred.clear()
        self._pending_forward_cotangents = []
        self._last_proxy_grad_input_is_none = ()
        self._last_input_spec = None
        self._last_input_leaf_is_tensor = ()
        self._last_static_input_leaves = ()

    def _capture_runtime_inputs(self, inputs: tuple[torch.Tensor, ...]) -> None:
        detached_inputs = []
        for value in inputs:
            detached = value.detach()
            detached_inputs.append(detached)
        detached_inputs = tuple(detached_inputs)
        self.runtime_state.last_inputs = detached_inputs
        self.runtime_state.last_input_requires_grad = tuple(value.requires_grad for value in inputs)
        self.runtime_state.cpu_rng_state = torch.random.get_rng_state()
        cuda_device = _find_first_cuda_device(detached_inputs)
        self.runtime_state.cuda_device = cuda_device
        if cuda_device is not None:
            self.runtime_state.cuda_rng_state = torch.cuda.get_rng_state(cuda_device)
        else:
            self.runtime_state.cuda_rng_state = None

    def _wrap_output_edges(self, output: Any) -> Any:
        flat_outputs, spec = tree_flatten(output)
        wrapped_outputs = []
        for value in flat_outputs:
            if torch.is_tensor(value) and value.requires_grad:
                wrapped_outputs.append(self._register_output_owner(value))
            else:
                wrapped_outputs.append(value)
        return tree_unflatten(wrapped_outputs, spec)

    def _reset_fresh_forward_state(self) -> None:
        self._last_proxy_grad_input_is_none = ()
        self._last_live_inputs = ()
        self._last_live_outputs = ()
        self._last_backward_anchor = None
        for deferred in self._pending_forward_cotangents:
            deferred.clear()
        self._pending_forward_cotangents = []

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if self.mode == "full":
            _assert_m2_autocast_disabled()
        tensor_inputs, input_spec, leaf_is_tensor, static_leaves = _flatten_call_inputs(args, kwargs)
        self._forward_generation += 1
        self._clear_registered_output_owners()
        self._capture_call_structure(input_spec, leaf_is_tensor, static_leaves)
        self._reset_fresh_forward_state()
        params = tuple(self.module.parameters())
        if self.mode == "full":
            function_cls = _HigherOrderLayerFunction
        elif self.mode == "ho_only":
            function_cls = _HigherOrderOnlyLayerFunction
        else:
            raise RuntimeError(f"unsupported higher-order checkpoint mode: {self.mode!r}")
        out = function_cls.apply(self, self._forward_generation, len(tensor_inputs), *tensor_inputs, *params)
        self._last_backward_anchor = out[-1]
        out = _pack_tensors(tuple(out[:-1]))
        out = _restore_output_structure(
            out,
            self._last_output_spec,
            self._last_output_leaf_is_tensor,
            self._last_static_output_leaves,
        )
        if torch.is_grad_enabled():
            out = self._wrap_output_edges(out)
        return out

    def _rebuild_flat_forward(self) -> tuple[torch.Tensor, ...]:
        _assert_m2_autocast_disabled()
        assert self.runtime_state.last_inputs
        rebuilt_inputs = tuple(
            value.detach().requires_grad_(requires_grad)
            for value, requires_grad in zip(
                self.runtime_state.last_inputs,
                self.runtime_state.last_input_requires_grad,
                strict=True,
            )
        )
        self._last_remat_inputs = rebuilt_inputs
        with torch.enable_grad(), _restore_region_rng(self):
            rebuilt_output = self._call_with_rebuilt_inputs(self.module, rebuilt_inputs)
        flat_outputs, spec, leaf_is_tensor, static_leaves = _flatten_output_structure(rebuilt_output)
        self._last_output_spec = spec
        self._last_output_leaf_is_tensor = leaf_is_tensor
        self._last_static_output_leaves = static_leaves
        self._last_output_examples = tuple(value.detach() for value in flat_outputs)
        return flat_outputs

    def _rebuild_forward(self) -> Any:
        flat_outputs = self._rebuild_flat_forward()
        return _restore_output_structure(
            flat_outputs,
            self._last_output_spec,
            self._last_output_leaf_is_tensor,
            self._last_static_output_leaves,
        )

    def _rebuild_forward_and_grad(
        self,
        *,
        grad_outputs: tuple[torch.Tensor | None, ...] | None = None,
        create_graph: bool = True,
        first_backward_input_indices: tuple[int, ...] | None = None,
    ) -> tuple[Any, Any]:
        with torch.enable_grad():
            flat_outputs = self._rebuild_flat_forward()
            assert self._last_remat_inputs
            normalized_grad_outputs = (
                tuple(torch.ones_like(value) for value in flat_outputs)
                if grad_outputs is None
                else grad_outputs
            )
            differentiable_outputs, differentiable_grad_outputs = _select_vjp_outputs(
                flat_outputs,
                normalized_grad_outputs,
            )
            grad_targets, restore_spec = _collect_grad_targets(self._last_remat_inputs, (), ())
            if first_backward_input_indices is not None:
                # Filter gradient outputs only. All differentiable inputs stay
                # in the forward graph and remain targets of the final backward.
                selected = set(first_backward_input_indices)
                pairs = [
                    (target, spec)
                    for target, spec in zip(grad_targets, restore_spec, strict=True)
                    if spec[1] in selected
                ]
                grad_targets = [target for target, _ in pairs]
                restore_spec = [spec for _, spec in pairs]
            if differentiable_outputs and grad_targets:
                grad_values = torch.autograd.grad(
                    differentiable_outputs,
                    grad_targets,
                    grad_outputs=differentiable_grad_outputs,
                    create_graph=create_graph,
                    allow_unused=True,
                )
            else:
                grad_values = tuple(None for _ in grad_targets)
        rebuilt_output = _restore_output_structure(
            flat_outputs,
            self._last_output_spec,
            self._last_output_leaf_is_tensor,
            self._last_static_output_leaves,
        )
        grad_inputs, _unused_grad_outputs, _unused_grad_params = _restore_grad_targets(
            restore_spec,
            grad_values,
            len(self._last_remat_inputs),
            0,
            0,
        )
        if len(grad_inputs) == 1:
            return rebuilt_output, grad_inputs[0]
        return rebuilt_output, grad_inputs


def higher_order_checkpoint_module(
    module: nn.Module,
    *,
    mode: PublicCheckpointMode = "full",
    joint_backward: bool = True,
) -> HigherOrderCheckpointModule:
    return HigherOrderCheckpointModule(module, mode=mode, joint_backward=joint_backward)


def double_backward_checkpoint_module(
    module: nn.Module,
    *,
    mode: PublicCheckpointMode = "M2",
    joint_backward: bool = True,
) -> HigherOrderCheckpointModule:
    return higher_order_checkpoint_module(module, mode=mode, joint_backward=joint_backward)


def _collect_regions_from_output_arg(output_arg: Any) -> tuple[HigherOrderCheckpointModule, ...]:
    flat_values, _spec = tree_flatten(output_arg)
    regions: list[HigherOrderCheckpointModule] = []
    seen: set[Any] = set()
    queue: deque[Any] = deque()
    for value in flat_values:
        if torch.is_tensor(value) and value.grad_fn is not None:
            queue.append(value.grad_fn)
    while queue:
        grad_fn = queue.popleft()
        if grad_fn in seen:
            continue
        seen.add(grad_fn)
        region_ref = _RUNTIME_STATE.output_grad_fn_owners.get(grad_fn)
        if region_ref is not None:
            region = region_ref()
            if region is not None and region not in regions:
                regions.append(region)
        for next_grad_fn, _ in getattr(grad_fn, "next_functions", ()):
            if next_grad_fn is not None:
                queue.append(next_grad_fn)
    return tuple(regions)


def _run_raw_higher_order_grad(
    grad_args: tuple[Any, ...],
    grad_kwargs: dict[str, Any],
    regions: tuple[HigherOrderCheckpointModule, ...],
):
    for region in regions:
        region.runtime_state.grad_in_forward = True
    try:
        requested_inputs = grad_args[1] if len(grad_args) > 1 else grad_kwargs.get("inputs", ())
        if not isinstance(requested_inputs, (torch.Tensor, torch.autograd.graph.GradientEdge)):
            # Share one materialization with autograd so a one-shot iterator
            # is not consumed before the actual gradient call.
            requested_inputs = tuple(requested_inputs)
            if len(grad_args) > 1:
                grad_args = (grad_args[0], requested_inputs, *grad_args[2:])
            elif "inputs" in grad_kwargs:
                grad_kwargs = dict(grad_kwargs, inputs=requested_inputs)
        with requested_grad_inputs(requested_inputs):
            return torch.autograd.grad(*grad_args, **grad_kwargs)
    finally:
        for region in regions:
            region.runtime_state.grad_in_forward = False


def higher_order_grad(*outputs: torch.Tensor, **kwargs: Any):
    output_arg = outputs[0] if outputs else kwargs.get("outputs", ())
    regions = _collect_regions_from_output_arg(output_arg)
    return _run_raw_higher_order_grad(outputs, kwargs, regions)
