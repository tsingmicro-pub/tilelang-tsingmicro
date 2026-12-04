"""Sliding-window pooling: max and average over 1-D and 2-D windows.

A window step reads a shifted tile of one channel plane with the affine elementwise index
(``x[i*sh + dh, j*sw + dw]``), which the emitter materializes with a gather-scatter SPM
copy; the steps are combined with max or add in f32. Padding is applied on the host, so the
reference's ``-inf`` and zero borders hold with one padded copy.

Output extents, ceil mode, dilation and the average divisor follow
``torch.nn.functional``. Pooled indices need a comparison that carries a position, so the
``Indices`` variants, the adaptive windows and rank-3 spatial windows are refused.
"""

import torch

import tilelang.language as T

from ..common import compile, require_float, tl_dtype
from ..device import device_guard, facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]


def _per_axis(op: str, value, ndim: int) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,) * ndim
    items = tuple(int(item) for item in value)
    if len(items) == 1:
        return items * ndim
    if len(items) != ndim:
        raise refuse(op, "param.window", f"expected {ndim} window values, got {items}")
    return items


def _out_extent(size: int, kernel: int, stride: int, padding: int, dilation: int, ceil: bool) -> int:
    span = size + 2 * padding - dilation * (kernel - 1) - 1
    if span < 0:
        return 0
    return -(-span // stride) + 1 if ceil else span // stride + 1


def _plane_buffers(rows: int, cols: int, buffers: int, budget: int) -> int:
    """A row block of a channel plane that fits the SPM budget."""
    for rpb in range(min(rows, 64), 0, -1):
        if rows % rpb == 0 and rpb * cols * 4 * buffers <= budget:
            return rpb
    raise refuse("pool", "shape.spm", f"a {rows}x{cols} channel plane exceeds the SPM budget")


def _plane_kernel(
    op: str,
    device,
    channels: int,
    height: int,
    width: int,
    out_shape,
    window,
    stride,
    kind,
    dtype,
    dilation: tuple[int, int] = (1, 1),
    reciprocal=None,
):
    """Pool one padded [1, H, W] plane per block; the output plane is [1, H_out, W_out].

    Average windows accumulate in f32 and scale by a per-output reciprocal table, which
    carries torch's divisor rule (the kernel size, the valid-element count, or
    ``divisor_override``) and its ceil-mode clipping.
    """
    out_h, out_w = out_shape
    kh, kw = window[0], window[1]
    sh, sw = stride[0], stride[1]
    dt = tl_dtype(dtype, op)
    pair = [(dh * dilation[0], dw * dilation[1]) for dh in range(kh) for dw in range(kw)]
    row_stride = sh
    row_wise = height == 1 and out_h == 1
    tile_shape = (out_w,) if row_wise else (out_h, out_w)

    @T.prim_func
    def kernel(
        X: T.Tensor((channels, height, width), dt),
        O: T.Tensor((channels, out_h, out_w), dt),
        RECIP: T.Tensor(tile_shape, "float32"),
    ):
        with T.Kernel(channels, threads=32) as by:
            a = T.alloc_shared((1, height, width), dt)
            # The channel plane is a region of a larger buffer, so name its extent.
            T.copy(X[by, 0:height, 0:width], a)
            if row_wise:
                # A one-row plane has a single live output axis.
                if kind == "max":
                    o = T.alloc_shared((out_w,), dt)
                    for step, (dh, dw) in enumerate(pair):
                        for j in T.Parallel(out_w):
                            if step == 0:
                                o[j] = a[0, dh, j * sw + dw]
                            else:
                                o[j] = T.max(o[j], a[0, dh, j * sw + dw])
                    T.copy(o, O[by, 0, 0:out_w])
                    return
                acc = T.alloc_shared((out_w,), "float32")
                scale = T.alloc_shared((out_w,), "float32")
                o = T.alloc_shared((out_w,), dt)
                T.copy(RECIP, scale)
                for step, (dh, dw) in enumerate(pair):
                    for j in T.Parallel(out_w):
                        if step == 0:
                            acc[j] = T.cast(a[0, dh, j * sw + dw], "float32")
                        else:
                            acc[j] = acc[j] + T.cast(a[0, dh, j * sw + dw], "float32")
                for j in T.Parallel(out_w):
                    o[j] = T.cast(acc[j] * scale[j], dt)
                T.copy(o, O[by, 0, 0:out_w])
                return
            if kind == "max":
                o = T.alloc_shared((out_h, out_w), dt)
                for step, (dh, dw) in enumerate(pair):
                    for i, j in T.Parallel(out_h, out_w):
                        if step == 0:
                            o[i, j] = a[0, i * row_stride + dh, j * sw + dw]
                        else:
                            o[i, j] = T.max(o[i, j], a[0, i * row_stride + dh, j * sw + dw])
                T.copy(o, O[by, 0:out_h, 0:out_w])
                return
            acc = T.alloc_shared((out_h, out_w), "float32")
            scale = T.alloc_shared((out_h, out_w), "float32")
            o = T.alloc_shared((out_h, out_w), dt)
            T.copy(RECIP, scale)
            for step, (dh, dw) in enumerate(pair):
                for i, j in T.Parallel(out_h, out_w):
                    if step == 0:
                        acc[i, j] = T.cast(a[0, i * row_stride + dh, j * sw + dw], "float32")
                    else:
                        acc[i, j] = acc[i, j] + T.cast(a[0, i * row_stride + dh, j * sw + dw], "float32")
            for i, j in T.Parallel(out_h, out_w):
                o[i, j] = T.cast(acc[i, j] * scale[i, j], dt)
            T.copy(o, O[by, 0:out_h, 0:out_w])

    del reciprocal
    return compile(kernel, device), 1


def _max_index_kernel(
    op: str,
    device,
    channels: int,
    height: int,
    width: int,
    out_shape,
    window: tuple[int, int],
    stride: tuple[int, int],
    dtype: torch.dtype,
    pad: tuple[int, int],
    in_width: int,
    dilation: tuple[int, int] = (1, 1),
):
    """Max pooling with the flat input index of the first maximum.

    The device has no compare-to-mask primitive, so equality is arithmetic:
    ``|a - max|`` is exactly zero for the maximum element and nonzero for every other,
    and ``min(|d| * BIG, 1)`` maps that to 0 or 1. A candidate ``flat + flag * LARGE``
    therefore orders the maximum first, and the smallest candidate is the first maximum
    in row-major window order -- the index torch reports.
    """

    out_h, out_w = out_shape
    kh, kw = window
    sh, sw = stride
    pad_h, pad_w = pad
    dt = tl_dtype(dtype, op)
    pair = [(dh * dilation[0], dw * dilation[1]) for dh in range(kh) for dw in range(kw)]
    big, large = 1e38, 1e12
    row_wise = height == 1 and out_h == 1
    # A one-row plane has one live output axis, and its tiles stay one-dimensional so
    # the affine store path is not involved.
    tile_shape = (out_w,) if row_wise else (out_h, out_w)

    @T.prim_func
    def kernel(
        X: T.Tensor((channels, height, width), dt),
        O: T.Tensor((channels, out_h, out_w), dt),
        IDX: T.Tensor((channels, out_h, out_w), "float32"),
        BASE: T.Tensor(tile_shape, "float32"),
    ):
        with T.Kernel(channels, threads=32) as by:
            a = T.alloc_shared((1, height, width), dt)
            o = T.alloc_shared(tile_shape, dt)
            idx = T.alloc_shared(tile_shape, "float32")
            base = T.alloc_shared(tile_shape, "float32")
            T.copy(X[by, 0:height, 0:width], a)
            T.copy(BASE, base)
            if row_wise:
                for step, (dh, dw) in enumerate(pair):
                    for j in T.Parallel(out_w):
                        if step == 0:
                            o[j] = a[0, dh, j * sw + dw]
                        else:
                            o[j] = T.max(o[j], a[0, dh, j * sw + dw])
                for step, (dh, dw) in enumerate(pair):
                    for j in T.Parallel(out_w):
                        if step == 0:
                            idx[j] = (
                                base[j]
                                + (dw - pad_w)
                                + T.min(
                                    T.abs(T.cast(a[0, dh, j * sw + dw], "float32") - T.cast(o[j], "float32")) * big,
                                    1.0,
                                )
                                * large
                            )
                        else:
                            idx[j] = T.min(
                                idx[j],
                                base[j]
                                + (dw - pad_w)
                                + T.min(
                                    T.abs(T.cast(a[0, dh, j * sw + dw], "float32") - T.cast(o[j], "float32")) * big,
                                    1.0,
                                )
                                * large,
                            )
            else:
                for step, (dh, dw) in enumerate(pair):
                    for i, j in T.Parallel(out_h, out_w):
                        if step == 0:
                            o[i, j] = a[0, i * sh + dh, j * sw + dw]
                        else:
                            o[i, j] = T.max(o[i, j], a[0, i * sh + dh, j * sw + dw])
                for step, (dh, dw) in enumerate(pair):
                    for i, j in T.Parallel(out_h, out_w):
                        if step == 0:
                            idx[i, j] = (
                                base[i, j]
                                + ((dh - pad_h) * in_width + (dw - pad_w))
                                + T.min(
                                    T.abs(T.cast(a[0, i * sh + dh, j * sw + dw], "float32") - T.cast(o[i, j], "float32")) * big,
                                    1.0,
                                )
                                * large
                            )
                        else:
                            idx[i, j] = T.min(
                                idx[i, j],
                                base[i, j]
                                + ((dh - pad_h) * in_width + (dw - pad_w))
                                + T.min(
                                    T.abs(T.cast(a[0, i * sh + dh, j * sw + dw], "float32") - T.cast(o[i, j], "float32")) * big,
                                    1.0,
                                )
                                * large,
                            )
            if row_wise:
                T.copy(o, O[by, 0, 0:out_w])
                T.copy(idx, IDX[by, 0, 0:out_w])
            else:
                T.copy(o, O[by, 0:out_h, 0:out_w])
                T.copy(idx, IDX[by, 0:out_h, 0:out_w])

    return compile(kernel, device)


def _index_base(out_shape: tuple[int, int], stride: tuple[int, int], in_width: int, device) -> torch.Tensor:
    """The flat input index of each window origin, one plane for every channel."""
    out_h, out_w = out_shape
    cols = torch.arange(out_w, dtype=torch.float32, device=device) * stride[1]
    if out_h == 1:
        return cols.contiguous()
    rows = torch.arange(out_h, dtype=torch.float32, device=device) * (stride[0] * in_width)
    return (rows[:, None] + cols[None, :]).contiguous()


def _reciprocals(
    out_shape: tuple[int, int],
    window: tuple[int, int],
    stride: tuple[int, int],
    dilation: tuple[int, int],
    padding: tuple[int, int],
    in_size: tuple[int, int],
    divisor_override,
    count_include_pad: bool,
    device,
) -> torch.Tensor:
    """One reciprocal divisor per output position, following torch's rule."""
    out_h, out_w = out_shape
    if divisor_override:
        return torch.full(out_shape, 1.0 / float(divisor_override), dtype=torch.float32, device=device)
    if count_include_pad:
        return torch.full(out_shape, 1.0 / float(window[0] * window[1]), dtype=torch.float32, device=device)
    rows = torch.arange(out_h, dtype=torch.float32, device=device)
    cols = torch.arange(out_w, dtype=torch.float32, device=device)
    in_h, in_w = in_size
    valid_h = torch.zeros(out_h, dtype=torch.float32, device=device)
    for dh in range(window[0]):
        pos = rows * stride[0] + dh * dilation[0] - padding[0]
        valid_h = valid_h + ((pos >= 0) & (pos < in_h)).float()
    valid_w = torch.zeros(out_w, dtype=torch.float32, device=device)
    for dw in range(window[1]):
        pos = cols * stride[1] + dw * dilation[1] - padding[1]
        valid_w = valid_w + ((pos >= 0) & (pos < in_w)).float()
    density = valid_h[:, None] * valid_w[None, :]
    return (1.0 / density).contiguous()


def _volume_pair(window, dilation):
    """Window steps in (depth, height, width), already scaled by the dilation."""
    kd, kh, kw = window
    dd_scale, dh_scale, dw_scale = dilation
    return [(dd * dd_scale, dh * dh_scale, dw * dw_scale) for dd in range(kd) for dh in range(kh) for dw in range(kw)]


def _volume_kernel(
    op: str,
    device,
    channels: int,
    depth: int,
    height: int,
    width: int,
    out_shape,
    window,
    stride,
    kind,
    dtype,
    dilation,
):
    """Pool one padded [D, H, W] volume per block.

    The tile keeps a leading unit axis so the three-axis nest addresses it, and the
    affine gather carries the three strides of a window step.
    """
    out_d, out_h, out_w = out_shape
    sd, sh, sw = stride
    dt = tl_dtype(dtype, op)
    pair = _volume_pair(window, dilation)

    @T.prim_func
    def kernel(
        X: T.Tensor((channels, depth, height, width), dt),
        O: T.Tensor((channels, out_d, out_h, out_w), dt),
        RECIP: T.Tensor((out_d, out_h, out_w), "float32"),
    ):
        with T.Kernel(channels, threads=32) as by:
            a = T.alloc_shared((1, depth, height, width), dt)
            T.copy(X[by, 0:depth, 0:height, 0:width], a)
            if kind == "max":
                o = T.alloc_shared((out_d, out_h, out_w), dt)
                for step, (dd, dh, dw) in enumerate(pair):
                    for k, i, j in T.Parallel(out_d, out_h, out_w):
                        if step == 0:
                            o[k, i, j] = a[0, k * sd + dd, i * sh + dh, j * sw + dw]
                        else:
                            o[k, i, j] = T.max(o[k, i, j], a[0, k * sd + dd, i * sh + dh, j * sw + dw])
                T.copy(o, O[by, 0:out_d, 0:out_h, 0:out_w])
                return
            acc = T.alloc_shared((out_d, out_h, out_w), "float32")
            scale = T.alloc_shared((out_d, out_h, out_w), "float32")
            o = T.alloc_shared((out_d, out_h, out_w), dt)
            T.copy(RECIP, scale)
            for step, (dd, dh, dw) in enumerate(pair):
                for k, i, j in T.Parallel(out_d, out_h, out_w):
                    if step == 0:
                        acc[k, i, j] = T.cast(a[0, k * sd + dd, i * sh + dh, j * sw + dw], "float32")
                    else:
                        acc[k, i, j] = acc[k, i, j] + T.cast(a[0, k * sd + dd, i * sh + dh, j * sw + dw], "float32")
            for k, i, j in T.Parallel(out_d, out_h, out_w):
                o[k, i, j] = T.cast(acc[k, i, j] * scale[k, i, j], dt)
            T.copy(o, O[by, 0:out_d, 0:out_h, 0:out_w])

    return compile(kernel, device)


def _max_index_volume_kernel(
    op: str,
    device,
    channels: int,
    depth: int,
    height: int,
    width: int,
    out_shape,
    window,
    stride,
    dtype,
    pad,
    in_size,
    dilation,
):
    """3-D max pooling with the flat input index of the first maximum."""
    out_d, out_h, out_w = out_shape
    sd, sh, sw = stride
    pad_d, pad_h, pad_w = pad
    _, in_h, in_w = in_size
    dt = tl_dtype(dtype, op)
    pair = _volume_pair(window, dilation)
    big, large = 1e38, 1e12
    cell = in_h * in_w

    @T.prim_func
    def kernel(
        X: T.Tensor((channels, depth, height, width), dt),
        O: T.Tensor((channels, out_d, out_h, out_w), dt),
        IDX: T.Tensor((channels, out_d, out_h, out_w), "float32"),
        BASE: T.Tensor((out_d, out_h, out_w), "float32"),
    ):
        with T.Kernel(channels, threads=32) as by:
            a = T.alloc_shared((1, depth, height, width), dt)
            o = T.alloc_shared((out_d, out_h, out_w), dt)
            idx = T.alloc_shared((out_d, out_h, out_w), "float32")
            base = T.alloc_shared((out_d, out_h, out_w), "float32")
            T.copy(X[by, 0:depth, 0:height, 0:width], a)
            T.copy(BASE, base)
            for step, (dd, dh, dw) in enumerate(pair):
                for k, i, j in T.Parallel(out_d, out_h, out_w):
                    if step == 0:
                        o[k, i, j] = a[0, k * sd + dd, i * sh + dh, j * sw + dw]
                    else:
                        o[k, i, j] = T.max(o[k, i, j], a[0, k * sd + dd, i * sh + dh, j * sw + dw])
            for step, (dd, dh, dw) in enumerate(pair):
                for k, i, j in T.Parallel(out_d, out_h, out_w):
                    if step == 0:
                        idx[k, i, j] = (
                            base[k, i, j]
                            + ((dd - pad_d) * cell + (dh - pad_h) * in_w + (dw - pad_w))
                            + T.min(
                                T.abs(
                                    T.cast(
                                        a[0, k * sd + dd, i * sh + dh, j * sw + dw],
                                        "float32",
                                    )
                                    - T.cast(o[k, i, j], "float32")
                                )
                                * big,
                                1.0,
                            )
                            * large
                        )
                    else:
                        idx[k, i, j] = T.min(
                            idx[k, i, j],
                            base[k, i, j]
                            + ((dd - pad_d) * cell + (dh - pad_h) * in_w + (dw - pad_w))
                            + T.min(
                                T.abs(
                                    T.cast(
                                        a[0, k * sd + dd, i * sh + dh, j * sw + dw],
                                        "float32",
                                    )
                                    - T.cast(o[k, i, j], "float32")
                                )
                                * big,
                                1.0,
                            )
                            * large,
                        )
            T.copy(o, O[by, 0:out_d, 0:out_h, 0:out_w])
            T.copy(idx, IDX[by, 0:out_d, 0:out_h, 0:out_w])

    return compile(kernel, device)


def _volume_base(out_shape, stride, in_size, device) -> torch.Tensor:
    """Flat input index of every window origin in the unpadded volume."""
    out_d, out_h, out_w = out_shape
    sd, sh, sw = stride
    _, in_h, in_w = in_size
    depth = torch.arange(out_d, dtype=torch.float32, device=device) * (sd * in_h * in_w)
    rows = torch.arange(out_h, dtype=torch.float32, device=device) * (sh * in_w)
    cols = torch.arange(out_w, dtype=torch.float32, device=device) * sw
    return (depth[:, None, None] + rows[None, :, None] + cols[None, None, :]).contiguous()


def _volume_reciprocals(
    out_shape,
    window,
    stride,
    dilation,
    padding,
    in_size,
    divisor_override,
    count_include_pad,
    device,
) -> torch.Tensor:
    """One reciprocal divisor per output position of a volume."""
    if divisor_override:
        return torch.full(out_shape, 1.0 / float(divisor_override), dtype=torch.float32, device=device)
    if count_include_pad:
        count = window[0] * window[1] * window[2]
        return torch.full(out_shape, 1.0 / float(count), dtype=torch.float32, device=device)
    axis_valid = []
    for axis in range(3):
        out = out_shape[axis]
        index = torch.arange(out, dtype=torch.float32, device=device)
        valid = torch.zeros(out, dtype=torch.float32, device=device)
        for offset in range(window[axis]):
            pos = index * stride[axis] + offset * dilation[axis] - padding[axis]
            valid = valid + ((pos >= 0) & (pos < in_size[axis])).float()
        axis_valid.append(valid)
    density = axis_valid[0][:, None, None] * axis_valid[1][None, :, None] * axis_valid[2][None, None, :]
    return (1.0 / density).contiguous()


def _pad(x: torch.Tensor, padding: tuple[int, ...], value: float, extra: tuple[int, ...] = ()) -> torch.Tensor:
    """Pad each spatial axis; `extra` adds to the right side only (ceil-mode tails)."""
    if not any(padding) and not any(extra):
        return x
    pads = []
    extras = list(extra) + [0] * (len(padding) - len(extra))
    for axis in reversed(range(len(padding))):
        pads.extend([padding[axis], padding[axis] + extras[axis]])
    import torch.nn.functional as F

    return F.pad(x, pads, mode="constant", value=value)


def _builder(op: str, kind: str, ndim: int, indices: bool):
    def build(*specs, **params):
        if indices and kind != "max":
            raise refuse(
                op,
                "output.index",
                "a pooled index is served for max windows only; the average window has no position to report",
            )
        (x,) = specs
        require_float(x.dtype, op)
        shape = tuple(x.shape)
        if len(shape) != ndim + 2:
            raise refuse(op, "shape.rank", f"{op} expects {ndim + 2} axes")
        if ndim not in (1, 2, 3):
            raise refuse(
                op,
                "shape.rank",
                f"{op}: a {ndim}-D window is not planned yet; 1-D to 3-D windows are served",
            )
        channels = int(shape[0]) * int(shape[1])
        spatial = tuple(int(size) for size in shape[2:])
        if ndim == 3:
            return _build_volume(op, kind, indices, x, channels, spatial, params)
        if ndim == 1:
            # A one-row plane: the window runs along its last axis, and (1, k) keeps
            # every window position on that row.
            height, width = 1, spatial[0]
            window = (1,) + _per_axis(op, params["kernel_size"], 1)
            stride = params.get("stride")
            stride = window if stride is None else (1,) + _per_axis(op, stride, 1)
            padding = (0,) + _per_axis(op, params.get("padding", 0), 1)
            dilation = (1,) + _per_axis(op, params.get("dilation", 1), 1)
            ceil = bool(params.get("ceil_mode", False))
            out_shape = (1, _out_extent(width, window[1], stride[1], padding[1], dilation[1], ceil))
        elif ndim == 2:
            height, width = spatial
            window = _per_axis(op, params["kernel_size"], 2)
            stride = params.get("stride")
            stride = window if stride is None else _per_axis(op, stride, 2)
            padding = _per_axis(op, params.get("padding", 0), 2)
            dilation = _per_axis(op, params.get("dilation", 1), 2)
            ceil = bool(params.get("ceil_mode", False))
            out_shape = (
                _out_extent(height, window[0], stride[0], padding[0], dilation[0], ceil),
                _out_extent(width, window[1], stride[1], padding[1], dilation[1], ceil),
            )
        if any(extent <= 0 for extent in out_shape):
            raise refuse(op, "shape.window", "the window produces an empty output")
        divisor_override = params.get("divisor_override")
        count_include_pad = bool(params.get("count_include_pad", True))
        device = x.device
        pad_value = float("-inf") if kind == "max" else 0.0
        # A ceil-mode window may reach past the plane; the tail is padding that a max
        # never selects and an average counts as zero.
        padded_h = height + 2 * padding[0]
        padded_w = width + 2 * padding[1]
        extra_h = max(0, (out_shape[0] - 1) * stride[0] + dilation[0] * (window[0] - 1) + 1 - padded_h)
        extra_w = max(0, (out_shape[1] - 1) * stride[1] + dilation[1] * (window[1] - 1) + 1 - padded_w)
        recip = torch.ones(
            (out_shape[1],) if out_shape[0] == 1 and ndim == 1 else out_shape,
            dtype=torch.float32,
            device=device,
        )
        if kind == "avg":
            recip = _reciprocals(
                out_shape,
                (window[0], window[1]),
                (stride[0], stride[1]),
                (dilation[0], dilation[1]),
                (padding[0], padding[1]),
                (int(spatial[0]) if ndim == 2 else 1, int(spatial[-1])),
                divisor_override,
                count_include_pad,
                device,
            )
        if indices:
            if ndim == 2 and max(int(spatial[0]), int(spatial[1])) ** 2 > 1 << 24:
                raise refuse(op, "shape.index", "a flat index above 2^24 is not exact in f32")
            index_kernel = _max_index_kernel(
                op,
                device,
                channels,
                padded_h + extra_h,
                padded_w + extra_w,
                out_shape,
                (window[0], window[1]),
                (stride[0], stride[1]),
                x.dtype,
                (padding[0], padding[1]),
                int(spatial[-1]),
                (dilation[0], dilation[1]),
            )
            base = _index_base(out_shape, (stride[0], stride[1]), int(spatial[-1]), device)

            class _IndexCallable:
                def __call__(self, tensor: torch.Tensor, **writes):
                    del writes
                    padded = _pad(tensor, padding, pad_value, (extra_h, extra_w))
                    planes = padded.reshape(channels, *padded.shape[2:])
                    produced = torch.empty(
                        (channels, out_shape[0], out_shape[1]),
                        dtype=tensor.dtype,
                        device=device,
                    )
                    produced_idx = torch.empty(
                        (channels, out_shape[0], out_shape[1]),
                        dtype=torch.float32,
                        device=device,
                    )
                    with device_guard(device):
                        index_kernel(planes, produced, produced_idx, base)
                    if ndim == 2:
                        out_shape_full = (*shape[:2], out_shape[0], out_shape[1])
                    else:
                        out_shape_full = (*shape[:2], out_shape[1])
                    return (
                        produced.reshape(out_shape_full),
                        produced_idx.to(torch.int64).reshape(out_shape_full),
                    )

            return _IndexCallable()

        kernel, rows = _plane_kernel(
            op,
            device,
            channels,
            padded_h + extra_h,
            padded_w + extra_w,
            out_shape,
            window,
            stride,
            kind,
            x.dtype,
            (dilation[0], dilation[1]),
            recip,
        )
        out_spatial = (out_shape[0],) if ndim == 2 else (out_shape[0], 1)

        class _Callable:
            def __call__(self, tensor: torch.Tensor, **writes):
                del writes
                # The kernel is built for the input dtype, so the padded copy keeps it;
                # only the accumulator works in f32.
                padded = _pad(tensor, padding, pad_value, (extra_h, extra_w))
                planes = padded.reshape(channels, *padded.shape[2:])
                produced = torch.empty((channels, out_shape[0], out_shape[1]), dtype=tensor.dtype, device=device)
                with device_guard(device):
                    kernel(planes, produced, recip)
                if ndim == 2:
                    out_shape_full = (*shape[:2], out_shape[0], out_shape[1])
                else:
                    out_shape_full = (*shape[:2], out_shape[1])
                return produced.reshape(out_shape_full)

        del out_spatial
        return _Callable()

    return build


def _adaptive_sizes(in_size: int, out_size: int, op: str):
    """Adaptive windows: (start, end) per output position, and the largest window."""
    starts = [(index * in_size) // out_size for index in range(out_size)]
    ends = [-(-((index + 1) * in_size) // out_size) for index in range(out_size)]
    if any(end <= start for start, end in zip(starts, ends, strict=True)):
        raise refuse(op, "param.output_size", "an adaptive window must hold at least one element")
    return starts, ends, max(end - start for start, end in zip(starts, ends, strict=True))


def _adaptive_axis(size: int, out_size: int, op: str):
    """Window starts, ends and a gather index of the padded axis."""
    starts, ends, kmax = _adaptive_sizes(size, out_size, op)
    # A slot past its own window end reads the one-element pad row (index `size`);
    # taking the next real row would pull a neighbour's value into the window.
    index = [
        starts[position] + offset if offset < ends[position] - starts[position] else size
        for position in range(out_size)
        for offset in range(kmax)
    ]
    return starts, ends, kmax, index


def _mean_pooling_kernel(op: str, device, channels: int, chunk: int, cols: int, dtype: torch.dtype):
    """Mean over `chunk` rows of a (channels, chunk, cols) plane.

    The chunk rows are the slice the caller gathered; the divisor travels as one
    reciprocal per slice and is broadcast into the tile.
    """
    dt = tl_dtype(dtype, op)
    budget = facts_of(device).spm_budget
    cpb = 1
    for candidate in (4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        if candidate <= cols and cols % candidate == 0 and (chunk * candidate * 4 + candidate * 12) <= budget:
            cpb = candidate
            break
    if cpb > cols:
        raise refuse(op, "shape.spm", f"a {chunk}x{cols} slice exceeds the SPM budget")
    tiles = cols // cpb
    # A Python list keeps the chunk unrolled; `range(...)` would trace as a TIR loop.
    steps = list(range(chunk))

    @T.prim_func
    def kernel(
        X: T.Tensor((channels, chunk, cols), dt),
        O: T.Tensor((channels, cols), dt),
        RECIP: T.Tensor((channels,), "float32"),
    ):
        with T.Kernel(channels, tiles, threads=32) as (bx, by):
            a = T.alloc_shared((chunk, cpb), dt)
            acc = T.alloc_shared((cpb,), "float32")
            o = T.alloc_shared((cpb,), dt)
            ratio = T.alloc_shared((1,), "float32")
            T.copy(X[bx, 0:chunk, by * cpb : (by + 1) * cpb], a)
            T.copy(RECIP[bx], ratio)
            for step in steps:
                for j in T.Parallel(cpb):
                    if step == 0:
                        acc[j] = T.cast(a[0, j], "float32")
                    else:
                        acc[j] = acc[j] + T.cast(a[step, j], "float32")
            for j in T.Parallel(cpb):
                o[j] = T.cast(acc[j] * ratio[0], dt)
            T.copy(o, O[bx, by * cpb : (by + 1) * cpb])

    return compile(kernel, device), cpb


def _mean_slices(seq_len: int, chunk: int, cu_seqlens, chunk_indices):
    """The (start, end) S-ranges the reference averages, in the caller's order."""
    if cu_seqlens is None:
        return [(start, min(start + chunk, seq_len)) for start in range(0, seq_len, chunk)]
    bounds = cu_seqlens.tolist()
    pairs = chunk_indices.tolist() if chunk_indices is not None else []
    slices = []
    for sequence, part in pairs:
        start = bounds[sequence] + part * chunk
        end = min(bounds[sequence] + (part + 1) * chunk, bounds[sequence + 1])
        slices.append((start, end))
    return slices


def _build_mean_pooling(op: str, x: torch.Tensor, params):
    """Chunked sequence mean: gather each slice's rows, then sum them in f32."""
    device = x.device
    shape = tuple(x.shape)
    if len(shape) != 4:
        raise refuse(op, "shape.rank", f"{op} expects [batch, seq, heads, dim], got {len(shape)} axes")
    batch, seq_len, heads, dim = (int(size) for size in shape)
    chunk = int(params.get("chunk_size", 0))
    if chunk <= 0:
        raise refuse(op, "param.chunk_size", "chunk_size must be positive")
    cols = heads * dim
    channels = batch
    kernel_pair = None

    class _MeanPooling:
        def __call__(self, tensor: torch.Tensor, cu_seqlens=None, chunk_indices=None, **writes):
            del writes
            slices = _mean_slices(int(tensor.shape[1]), chunk, cu_seqlens, chunk_indices)
            count = len(slices)
            if count == 0:
                return torch.empty((int(tensor.shape[0]), 0, heads, dim), dtype=tensor.dtype, device=device)
            # One pad row (index S) supplies the slots past a slice's end.
            index = torch.tensor(
                [start + offset if offset < end - start else int(tensor.shape[1]) for start, end in slices for offset in range(chunk)],
                dtype=torch.long,
                device=device,
            )
            # One zero row past the sequence supplies the slots beyond a slice's end.
            import torch.nn.functional as F

            padded = F.pad(tensor, (0, 0, 0, 0, 0, 1), mode="constant", value=0.0)
            gathered = padded[:, index].reshape(channels * count, chunk, cols)
            nonlocal kernel_pair
            if kernel_pair is None or kernel_pair[0] != count:
                kernel_pair = (_mean_pooling_kernel(op, device, channels * count, chunk, cols, tensor.dtype), count)
            kernel, cpb = kernel_pair[0]
            recip = torch.empty(channels * count, dtype=torch.float32, device=device)
            recip.copy_(
                torch.tensor(
                    [1.0 / float(end - start) for _ in range(channels) for start, end in slices],
                    dtype=torch.float32,
                )
            )
            produced = torch.empty((channels * count, cols), dtype=tensor.dtype, device=device)
            with device_guard(device):
                kernel(gathered, produced, recip)
            return produced.reshape(channels, count, heads, dim)

    return _MeanPooling()


def _build_adaptive(op: str, kind: str, indices: bool, x: torch.Tensor, channels: int, params):
    """Adaptive 2-D pooling as a fixed window over a host-side gathered plane.

    Each output position owns a window of ``kmax`` slots; the slots past its own end
    read one pad plane, and a per-position reciprocal table supplies the average
    divisor. The gathered plane is then an ordinary window of size ``kmax``.
    """
    device = x.device
    shape = tuple(x.shape)
    in_h, in_w = int(shape[-2]), int(shape[-1])
    output_size = params.get("output_size")
    if output_size is None:
        out_h, out_w = in_h, in_w
    elif isinstance(output_size, int):
        out_h = out_w = output_size
    else:
        values = list(output_size)
        if len(values) != 2:
            raise refuse(op, "param.output_size", f"expected two output extents, got {values}")
        out_h = in_h if values[0] is None else int(values[0])
        out_w = in_w if values[1] is None else int(values[1])
    if out_h <= 0 or out_w <= 0:
        raise refuse(op, "param.output_size", "the output extents must be positive")

    starts_h, ends_h, kh, index_h = _adaptive_axis(in_h, out_h, op)
    starts_w, ends_w, kw, index_w = _adaptive_axis(in_w, out_w, op)
    pad_value = float("-inf") if kind == "max" else 0.0
    out_shape = (out_h, out_w)
    # The gathered plane is `out_h * kh` rows of `out_w * kw` columns.
    gathered_h, gathered_w = out_h * kh, out_w * kw

    counts_h = [end - start for start, end in zip(starts_h, ends_h, strict=True)]
    counts_w = [end - start for start, end in zip(starts_w, ends_w, strict=True)]
    recip_plane = torch.empty(out_shape, dtype=torch.float32, device=device)
    recip_plane.copy_(
        torch.tensor(
            [[1.0 / (counts_h[i] * counts_w[j]) for j in range(out_w)] for i in range(out_h)],
            dtype=torch.float32,
        )
    )
    index_h_t = torch.tensor(index_h, dtype=torch.long, device=device)
    index_w_t = torch.tensor(index_w, dtype=torch.long, device=device)

    input_dtype = x.dtype
    if indices:
        kernel = _max_index_kernel(
            op,
            device,
            channels,
            gathered_h,
            gathered_w,
            out_shape,
            (kh, kw),
            (kh, kw),
            input_dtype,
            (0, 0),
            gathered_w,
        )
        base = _index_base(out_shape, (kh, kw), gathered_w, device)
        # Map a gathered flat position back to the unpadded input.
        table = torch.empty(gathered_h * gathered_w, dtype=torch.int64, device=device)
        table.copy_(
            torch.tensor(
                [
                    (
                        index_h[g // gathered_w] * in_w + index_w[g % gathered_w]
                        if index_h[g // gathered_w] < in_h and index_w[g % gathered_w] < in_w
                        else 0
                    )
                    for g in range(gathered_h * gathered_w)
                ],
                dtype=torch.int64,
            )
        )

        class _AdaptiveIndexCallable:
            def __call__(self, tensor: torch.Tensor, **writes):
                del writes
                padded = _pad(tensor, (0, 0), pad_value, (1, 1))
                gathered = padded[..., index_h_t, :][..., :, index_w_t]
                planes = gathered.reshape(-1, gathered_h, gathered_w)
                produced = torch.empty((channels, *out_shape), dtype=input_dtype, device=device)
                produced_idx = torch.empty((channels, *out_shape), dtype=torch.float32, device=device)
                with device_guard(device):
                    kernel(planes, produced, produced_idx, base)
                flat = produced_idx.reshape(-1).to(torch.int64)
                remapped = torch.take(table, flat).reshape(channels, *out_shape)
                return produced.reshape(*shape[:-2], *out_shape), remapped.reshape(*shape[:-2], *out_shape)

        return _AdaptiveIndexCallable()

    kernel, _ = _plane_kernel(
        op,
        device,
        channels,
        gathered_h,
        gathered_w,
        out_shape,
        (kh, kw),
        (kh, kw),
        kind,
        input_dtype,
        (1, 1),
        recip_plane,
    )

    class _AdaptiveCallable:
        def __call__(self, tensor: torch.Tensor, **writes):
            del writes
            padded = _pad(tensor, (0, 0), pad_value, (1, 1))
            gathered = padded[..., index_h_t, :][..., :, index_w_t]
            planes = gathered.reshape(-1, gathered_h, gathered_w)
            produced = torch.empty((channels, *out_shape), dtype=input_dtype, device=device)
            recip = recip_plane.reshape(-1) if out_h == 1 else recip_plane
            with device_guard(device):
                kernel(planes, produced, recip)
            return produced.reshape(*shape[:-2], *out_shape)

    return _AdaptiveCallable()


def _build_volume(op: str, kind: str, indices: bool, x: torch.Tensor, channels: int, spatial, params):
    """Plan a 3-D window over one padded volume per block."""
    device = x.device
    depth, height, width = (int(size) for size in spatial)
    window = _per_axis(op, params["kernel_size"], 3)
    stride = params.get("stride")
    stride = window if stride is None else _per_axis(op, stride, 3)
    padding = _per_axis(op, params.get("padding", 0), 3)
    dilation = _per_axis(op, params.get("dilation", 1), 3)
    ceil = bool(params.get("ceil_mode", False))
    out_shape = tuple(_out_extent(spatial[axis], window[axis], stride[axis], padding[axis], dilation[axis], ceil) for axis in range(3))
    if any(extent <= 0 for extent in out_shape):
        raise refuse(op, "shape.window", "the window produces an empty output")
    if indices and depth * height * width >= 1 << 24:
        raise refuse(op, "shape.index", "a flat index above 2^24 is not exact in f32")

    padded = tuple(size + 2 * pad for size, pad in zip(spatial, padding))
    extra = tuple(
        max(0, (out_shape[axis] - 1) * stride[axis] + dilation[axis] * (window[axis] - 1) + 1 - padded[axis]) for axis in range(3)
    )
    pad_value = float("-inf") if kind == "max" else 0.0
    padded_full = tuple(size + tail for size, tail in zip(padded, extra))
    out_full = (*x.shape[:2], *out_shape)

    if kind == "avg":
        recip = _volume_reciprocals(
            out_shape,
            window,
            stride,
            dilation,
            padding,
            spatial,
            params.get("divisor_override"),
            bool(params.get("count_include_pad", True)),
            device,
        )
    else:
        recip = torch.ones(out_shape, dtype=torch.float32, device=device)

    if indices:
        kernel = _max_index_volume_kernel(
            op,
            device,
            channels,
            *padded_full,
            out_shape,
            window,
            stride,
            x.dtype,
            padding,
            spatial,
            dilation,
        )
        base = _volume_base(out_shape, stride, spatial, device)

        class _IndexCallable:
            def __call__(self, tensor: torch.Tensor, **writes):
                del writes
                padded_tensor = _pad(tensor, padding, pad_value, extra)
                volumes = padded_tensor.reshape(channels, *padded_full)
                produced = torch.empty((channels, *out_shape), dtype=tensor.dtype, device=device)
                produced_idx = torch.empty((channels, *out_shape), dtype=torch.float32, device=device)
                with device_guard(device):
                    kernel(volumes, produced, produced_idx, base)
                return (
                    produced.reshape(out_full),
                    produced_idx.to(torch.int64).reshape(out_full),
                )

        return _IndexCallable()

    kernel = _volume_kernel(
        op,
        device,
        channels,
        *padded_full,
        out_shape,
        window,
        stride,
        kind,
        x.dtype,
        dilation,
    )

    class _Callable:
        def __call__(self, tensor: torch.Tensor, **writes):
            del writes
            padded_tensor = _pad(tensor, padding, pad_value, extra)
            volumes = padded_tensor.reshape(channels, *padded_full)
            produced = torch.empty((channels, *out_shape), dtype=tensor.dtype, device=device)
            with device_guard(device):
                kernel(volumes, produced, recip)
            return produced.reshape(out_full)

    return _Callable()


def _adaptive_builder(op: str, indices: bool):
    def build(*specs, **params):
        (x,) = specs
        require_float(x.dtype, op)
        shape = tuple(x.shape)
        if len(shape) not in (3, 4):
            raise refuse(op, "shape.rank", f"{op} expects [C, H, W] or [B, C, H, W]")
        channels = int(shape[-3])
        # The plane grid covers every leading axis (batch and channel).
        planes = 1
        for size in shape[:-3]:
            planes *= int(size)
        kind = "avg" if "Avg" in op else "max"
        return _build_adaptive(op, kind, indices, x, channels * planes, params)

    return build


def _mean_pooling_builder(op: str):
    def build(*specs, **params):
        (x, *rest) = specs
        del rest
        require_float(x.dtype, op)
        return _build_mean_pooling(op, x, params)

    return build


BUILDERS = {
    "AdaptiveAvgPool2dFwdOp": _adaptive_builder("AdaptiveAvgPool2dFwdOp", False),
    "AdaptiveMaxPool2dFwdOp": _adaptive_builder("AdaptiveMaxPool2dFwdOp", False),
    "AdaptiveMaxPool2dIndicesFwdOp": _adaptive_builder("AdaptiveMaxPool2dIndicesFwdOp", True),
    "AvgPool1dFwdOp": _builder("AvgPool1dFwdOp", "avg", 1, False),
    "AvgPool2dFwdOp": _builder("AvgPool2dFwdOp", "avg", 2, False),
    "AvgPool3dFwdOp": _builder("AvgPool3dFwdOp", "avg", 3, False),
    "MaxPool1dFwdOp": _builder("MaxPool1dFwdOp", "max", 1, False),
    "MaxPool1dIndicesFwdOp": _builder("MaxPool1dIndicesFwdOp", "max", 1, True),
    "MaxPool2dFwdOp": _builder("MaxPool2dFwdOp", "max", 2, False),
    "MaxPool2dIndicesFwdOp": _builder("MaxPool2dIndicesFwdOp", "max", 2, True),
    "MaxPool3dFwdOp": _builder("MaxPool3dFwdOp", "max", 3, False),
    "MaxPool3dIndicesFwdOp": _builder("MaxPool3dIndicesFwdOp", "max", 3, True),
    "MeanPoolingFwdOp": _mean_pooling_builder("MeanPoolingFwdOp"),
}
