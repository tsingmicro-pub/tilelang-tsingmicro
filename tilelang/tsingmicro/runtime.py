# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Kuiper loader and launcher for TX81 ELF artifacts.

The kernel ABI used by the T1 kernel is a single ``void *args`` buffer of
64-bit slots. Pointers and scalars are packed by the caller; the kernel loads
them at 8-byte offsets.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, byref, c_char_p, c_int, c_uint32, c_uint64, c_void_p
from pathlib import Path


class Dim3(ctypes.Structure):
    _fields_ = [("x", c_uint32), ("y", c_uint32), ("z", c_uint32)]


def _kuiper_lib() -> Path:
    explicit = os.environ.get("KUIPER_LIB")
    if explicit:
        return Path(explicit)
    return Path("/usr/local/kuiper/lib/libhpgr.so")


def _load_library() -> ctypes.CDLL:
    path = _kuiper_lib()
    if not path.is_file():
        raise RuntimeError(f"cannot find the Kuiper runtime: {path}")
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    lib.txSetDevice.argtypes = [c_int]
    lib.txSetDevice.restype = c_int
    lib.txModuleLoad.argtypes = [POINTER(c_void_p), c_char_p, c_uint32]
    lib.txModuleLoad.restype = c_int
    lib.txModuleGetFunction.argtypes = [POINTER(c_void_p), c_void_p, c_char_p]
    lib.txModuleGetFunction.restype = c_int
    lib.txLaunchKernel.argtypes = [c_void_p, Dim3, Dim3, c_void_p, c_uint32, c_uint32, c_void_p]
    lib.txLaunchKernel.restype = c_int
    lib.txStreamSynchronize.argtypes = [c_void_p]
    lib.txStreamSynchronize.restype = c_int
    return lib


def _check(code: int, operation: str) -> None:
    if code != 0:
        raise RuntimeError(f"{operation} failed with TX error 0x{code:x}")


def _default_device() -> int:
    try:
        import torch
        import torch_txda  # noqa: F401

        return int(torch.txda.current_device())
    except Exception:
        return 0


def device_available() -> bool:
    try:
        import torch
        import torch_txda  # noqa: F401

        return bool(torch.txda.is_available())
    except Exception:
        return False


def current_stream(device: int = 0) -> int | None:
    try:
        import torch
        import torch_txda  # noqa: F401
    except Exception:
        return None
    stream = torch.txda.current_stream(device)
    value = getattr(stream, "txda_stream", None)
    if value is not None:
        return int(value)
    raw = getattr(torch_txda._C, "_txda_getCurrentRawStream", None)
    return int(raw(device)) if raw is not None else None


class TxdaModule:
    """One loaded TX81 kernel module."""

    def __init__(self, elf: bytes, kernel_name: str, device: int | None = None):
        device = _default_device() if device is None else device
        self.device = device
        self.kernel_name = kernel_name
        self._lib = _load_library()
        _check(self._lib.txSetDevice(device), "txSetDevice")

        self._module = c_void_p()
        self._elf_buffer = ctypes.create_string_buffer(elf, len(elf))
        _check(
            self._lib.txModuleLoad(
                byref(self._module),
                ctypes.cast(self._elf_buffer, c_char_p),
                c_uint32(len(elf)),
            ),
            "txModuleLoad",
        )

        self._function = c_void_p()
        _check(
            self._lib.txModuleGetFunction(byref(self._function), self._module, kernel_name.encode()),
            "txModuleGetFunction",
        )

    def launch(
        self,
        *arguments: int,
        grid: tuple[int, int, int] = (1, 1, 1),
        block: tuple[int, int, int] = (1, 1, 1),
        stream: int | None = None,
        device: int | None = None,
    ) -> None:
        target_device = self.device if device is None else device
        _check(self._lib.txSetDevice(target_device), "txSetDevice")

        values = (c_uint64 * len(arguments))(*[int(value) & 0xFFFFFFFFFFFFFFFF for value in arguments])
        stream_ptr = c_void_p(stream) if stream is not None else c_void_p(0)
        _check(
            self._lib.txLaunchKernel(
                self._function,
                Dim3(*grid),
                Dim3(*block),
                ctypes.cast(values, c_void_p),
                c_uint32(len(arguments) * 8),
                c_uint32(0),
                stream_ptr,
            ),
            "txLaunchKernel",
        )

    def synchronize(self, stream: int | None = None) -> None:
        stream_ptr = c_void_p(stream) if stream is not None else c_void_p(0)
        _check(self._lib.txStreamSynchronize(stream_ptr), "txStreamSynchronize")
