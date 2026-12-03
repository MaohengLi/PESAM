"""Keep selected frozen Llama weights on the CPU during single-GPU LoRA."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, bias):
        ctx.input_dtype = inputs.dtype
        ctx.save_for_backward(weight)
        device_weight = weight.to(device=inputs.device)
        device_bias = bias.to(device=inputs.device) if bias is not None else None
        # Autograd retains the CPU parameter. The GPU copy is needed only for
        # this call, including when a checkpointed decoder recomputes it.
        return F.linear(inputs, device_weight, device_bias)

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (weight,) = ctx.saved_tensors
        device_weight = weight.to(device=grad_output.device, dtype=grad_output.dtype)
        grad_input = grad_output.matmul(device_weight)
        return grad_input.to(dtype=ctx.input_dtype), None, None


class _OffloadedLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        # Keep the original Parameter objects and checkpoint field names.
        self.register_parameter("weight", linear.weight)
        self.register_parameter("bias", linear.bias)

    def forward(self, inputs):
        return _FrozenLinear.apply(inputs, self.weight, self.bias)


def deploy_llama_frozen_cpu_offload(peft_model, device, layer_count):
    """Place a CPU-loaded Llama and offload base projections in its last layers.

    LoRA adapters, other parameters and buffers stay on the requested CUDA
    device. Returns the paths of the projections whose weights stay on CPU.
    """
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Frozen Llama CPU offload requires a CUDA compute device")
    base = peft_model.get_base_model()
    if getattr(base.config, "model_type", None) != "llama" or not hasattr(base, "layers"):
        raise ValueError("Frozen CPU offload requires a PEFT-wrapped LlamaModel")
    if isinstance(layer_count, bool) or not isinstance(layer_count, int) or not 0 < layer_count <= len(base.layers):
        raise ValueError("Frozen CPU offload layer count must fit the Llama decoder")

    targets = []
    first = len(base.layers) - layer_count
    for index in range(first, len(base.layers)):
        layer = base.layers[index]
        for component, names in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            block = getattr(layer, component)
            for name in names:
                projection = getattr(block, name)
                # Install inside the wrapper so its LoRA branch stays intact.
                wrapped = hasattr(projection, "base_layer")
                parent, attr = (projection, "base_layer") if wrapped else (block, name)
                linear = getattr(parent, attr)
                path = f"layers.{index}.{component}.{name}"
                if wrapped:
                    path += ".base_layer"
                if not isinstance(linear, nn.Linear) or any(
                    parameter.device.type != "cpu" or parameter.dtype != torch.bfloat16 or parameter.requires_grad
                    for parameter in linear.parameters(recurse=False)
                ):
                    raise ValueError(f"Offload requires a frozen CPU BF16 linear at {path}")
                targets.append((parent, attr, path, linear))

    for parent, attr, _, linear in targets:
        setattr(parent, attr, _OffloadedLinear(linear))

    for module in peft_model.modules():
        if not isinstance(module, _OffloadedLinear):
            # Recurse through modules() so a parent's transfer never moves
            # an offloaded child parameter or allocates the whole GPU model.
            module._apply(lambda tensor: tensor.to(device=device), recurse=False)
    return tuple(path for _, _, path, _ in targets)
