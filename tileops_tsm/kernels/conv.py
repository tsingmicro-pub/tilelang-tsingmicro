"""Convolution (1-D, 2-D, 3-D) as im2col on the device plus the tiled GEMM.

The device dialect has no convolution instruction wired, so the lowered patch
matrix is built on the host from the same device tensors (as pooling's adaptive
windows are) and multiplied by the tiled GEMM kernel. Every group runs its own
GEMM over ``C_in // groups`` input channels; the patch matrix and the weight are
zero-padded to tile-friendly extents and the result is cropped back, which is
exact because the padded lanes contribute zeros to the f32 accumulation.
"""

import torch
import torch.nn.functional as F

from ..common import require_float
from ..errors import refuse
from .gemm import _gemm_kernel

__all__ = ["BUILDERS"]

# The GEMM plans in factors of these; pad each extent to the smallest one that
# keeps the K loop inside its step limit.
_M_TILE = 64
_N_TILE = 64


def _per_axis(value, ndim: int, op: str, name: str) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,) * ndim
    items = tuple(int(item) for item in value)
    if len(items) != ndim:
        raise refuse(op, f"param.{name}", f"{name} needs {ndim} axes, got {len(items)}")
    return items


def _padding(padding, ndim: int, out_spatial, kernel, strides, dilations, op: str):
    """Symmetric pad per axis; ``valid`` is zero and ``same`` is split per axis."""
    if isinstance(padding, str):
        mode = padding.lower()
        if mode == "valid":
            return (0,) * ndim
        if mode == "same":
            if any(stride != 1 for stride in strides):
                raise refuse(op, "param.padding", "same padding needs a unit stride here")
            return tuple(((k - 1) * d) // 2 for k, d in zip(kernel, dilations))
        raise refuse(op, "param.padding", f"unsupported padding {padding!r}")
    return _per_axis(padding, ndim, op, "padding")


def _out_extents(spatial, kernel, strides, dilations, pads):
    return tuple(
        (extent + 2 * pad - dil * (k - 1) - 1) // stride + 1
        for extent, k, stride, dil, pad in zip(spatial, kernel, strides, dilations, pads)
    )


def _pad_extent(value: int, tile: int) -> int:
    return max(tile, ((value + tile - 1) // tile) * tile)


def _k_pad(k: int) -> int:
    """The smallest padding of K that the GEMM's K loop accepts."""
    for tile in (512, 256, 128, 64, 32, 16, 8, 4):
        padded = ((k + tile - 1) // tile) * tile
        if padded // tile <= 256:
            return padded
    raise refuse("ConvFwdOp", "shape.k", f"a {k}-wide contraction has no GEMM tiling")


def _im2col(x: torch.Tensor, kernel, strides, dilations, pads, out_spatial):
    """``[N, C, *spatial]`` to ``[N * prod(out), C * prod(kernel)]`` patch matrix.

    Each spatial axis is unfolded into its output positions and then subsampled
    by the dilation, which selects the dilated taps without materializing the
    zeros between them.
    """

    ndim = len(kernel)
    # F.pad takes the last axis first.
    pad_pairs = []
    for axis in reversed(range(ndim)):
        pad_pairs.extend([pads[axis], pads[axis]])
    view = F.pad(x, tuple(pad_pairs)) if any(pads) else x
    for axis in range(ndim):
        window = dilations[axis] * (kernel[axis] - 1) + 1
        view = view.unfold(2 + axis, window, strides[axis])
        view = view[..., :: dilations[axis]]
    # [N, out..., C, kernel...] with the channel before the kernel axes.
    order = [0] + list(range(2, 2 + ndim)) + [1] + list(range(2 + ndim, 2 + 2 * ndim))
    view = view.permute(order).contiguous()
    return view.reshape(view.shape[0] * _product(out_spatial), -1)


def _product(values) -> int:
    total = 1
    for value in values:
        total *= int(value)
    return total


def _conv_builder(op: str, ndim: int):
    def build(*specs, **params):
        x, weight = specs[0], specs[1]
        require_float(x.dtype, op)
        if weight.dtype != x.dtype:
            raise refuse(op, "dtype.mixed", "the input and the weight must share one dtype")
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise refuse(op, "dtype.unsupported", "convolution runs on float16 or bfloat16")
        shape = tuple(int(v) for v in x.shape)
        w_shape = tuple(int(v) for v in weight.shape)
        if len(shape) != ndim + 2 or len(w_shape) != ndim + 2:
            raise refuse(op, "shape.rank", f"a {ndim}-D convolution needs rank {ndim + 2}")
        batch, channels = shape[0], shape[1]
        spatial = shape[2:]
        c_out, c_in_g = w_shape[0], w_shape[1]
        kernel = w_shape[2:]
        groups = int(params.get("groups", 1) or 1)
        if groups <= 0 or channels % groups or c_out % groups:
            raise refuse(op, "param.groups", "groups must divide both channel counts")
        if c_in_g != channels // groups:
            raise refuse(op, "shape.weight", "the weight's input channels disagree with groups")
        strides = _per_axis(params.get("stride", 1), ndim, op, "stride")
        dilations = _per_axis(params.get("dilation", 1), ndim, op, "dilation")
        pads = _padding(params.get("padding", 0), ndim, spatial, kernel, strides, dilations, op)
        out_spatial = _out_extents(spatial, kernel, strides, dilations, pads)
        if any(extent <= 0 for extent in out_spatial):
            raise refuse(op, "shape.out", f"the output extents {out_spatial} are not positive")
        device = x.device
        rows = batch * _product(out_spatial)
        k = c_in_g * _product(kernel)
        c_out_g = c_out // groups
        k_pad = _k_pad(k)
        n_pad = _pad_extent(c_out_g, 4)
        chunk = max(_M_TILE, min(rows, 1 << 20))
        m_pad = _pad_extent(chunk, _M_TILE)
        gemm = _gemm_kernel(op, m_pad, n_pad, k_pad, x.dtype, False, True, device)
        out_shape = (batch, c_out, *out_spatial)

        class _Callable:
            def __call__(self, input_tensor, weight_tensor, bias_tensor=None, **writes):
                out = torch.empty(out_shape, dtype=input_tensor.dtype, device=device)
                zero = torch.zeros((n_pad,), dtype=input_tensor.dtype, device=device)
                out_rows = out.reshape(batch, c_out, rows // batch)
                with torch.no_grad():
                    for group in range(groups):
                        start_in = group * c_in_g
                        start_out = group * c_out_g
                        columns = _im2col(
                            input_tensor[:, start_in : start_in + c_in_g],
                            kernel,
                            strides,
                            dilations,
                            pads,
                            out_spatial,
                        ).to(input_tensor.dtype)
                        group_weight = weight_tensor[start_out : start_out + c_out_g].reshape(c_out_g, k)
                        padded_weight = torch.zeros((n_pad, k_pad), dtype=input_tensor.dtype, device=device)
                        padded_weight[:c_out_g, :k] = group_weight
                        if bias_tensor is None:
                            padded_bias = zero
                        else:
                            padded_bias = torch.zeros((n_pad,), dtype=input_tensor.dtype, device=device)
                            padded_bias[:c_out_g] = bias_tensor[start_out : start_out + c_out_g]
                        produced = torch.empty((m_pad, n_pad), dtype=input_tensor.dtype, device=device)
                        # The patch rows are (batch, output position); keep them in
                        # that order and move the channel axis out once at the end.
                        grouped = torch.empty((rows, c_out_g), dtype=input_tensor.dtype, device=device)
                        for begin in range(0, rows, chunk):
                            count = min(chunk, rows - begin)
                            block = torch.zeros((m_pad, k_pad), dtype=input_tensor.dtype, device=device)
                            block[:count, :k] = columns[begin : begin + count]
                            gemm(block, padded_weight, padded_bias, produced)
                            grouped[begin : begin + count] = produced[:count, :c_out_g]
                        out_rows[:, start_out : start_out + c_out_g, :] = grouped.reshape(batch, rows // batch, c_out_g).permute(0, 2, 1)
                return out

        return _Callable()

    return build


BUILDERS = {
    "Conv1dFwdOp": _conv_builder("Conv1dFwdOp", 1),
    "Conv2dFwdOp": _conv_builder("Conv2dFwdOp", 2),
    "Conv3dFwdOp": _conv_builder("Conv3dFwdOp", 3),
}
