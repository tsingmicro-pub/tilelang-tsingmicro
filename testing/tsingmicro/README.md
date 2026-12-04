# TsingMicro MLIR Tests

This directory holds only the `.mlir` inputs used by the TX81 tests. The Python
tests live under `testing/python/tsingmicro/`; they reference these files from
here.

## Device Selection

The test runner selects a TX81 device before starting the pytest process:

- default candidates: `26,24,28`, tried in that order;
- each candidate is probed in a separate process with
  `TXDA_VISIBLE_DEVICES=<candidate>`;
- the first device that can allocate and synchronize a small tensor is exposed
  to the test process as `TXDA_VISIBLE_DEVICES=<candidate>`;
- the test process sees exactly one device. Do not probe multiple visible
  devices in one process; the TXDA allocator can abort during multi-device
  allocate/free.

Override the choice:

```bash
# pin one device
./run_tsm_mlir_tests.sh --suite testing/python/tsingmicro --txda-device 24

# try a custom candidate order
./run_tsm_mlir_tests.sh --suite testing/python/tsingmicro --txda-devices 28,26,24

# external environment wins unless --txda-device is given
TXDA_VISIBLE_DEVICES=28 ./run_tsm_mlir_tests.sh --suite testing/python/tsingmicro
```

## Python Tests

- `test_tsingmicro_opt.py`: `tx81` CRT lowering and `xta-to-tx81` FileCheck.
- `test_tsingmicro_runtime.py`: MLIR to RISC-V ELF compilation, Kuiper load/launch,
  and on-device copy/fill checks.
- `test_tsingmicro_emitter.py`: emitted `xta` copy/fill kernels compiled to
  RISC-V ELFs and launched on device with kernel parameters.
- `test_tsingmicro_jit.py`: explicit `target="tx81"`, default target, and
  default target/execution all compile and launch a copy kernel on device.
- `test_tsingmicro_elementwise.py`: on-device elementwise and none/scalar/
  inner/outer broadcast checks, including f16, bf16, and integer dtypes.
