# TX81 DMA 与布局拷贝路径

本文记录 TX81 后端的 DMA 路径：`tx81.gatherscatter`、硬件 TDMA 变换
`tx81.nchw2nhwc`（实验，未启用），以及分块 GEMM 使用的 strided 描述符
`tx81.rdma4d` / `tx81.wdma4d`（§7，记录该指令的完整契约与踩坑结论）。
当前编译器使用 `tx81.gatherscatter`（布局变换）与
`tx81.rdma4d`/`wdma4d`（分块 GEMM 的 tile 搬运）；`tx81.nchw2nhwc` 保留为
实验路径，供厂商跟进和后续复现使用。

## 1. 两条路径概览

| 维度 | `tx81.gatherscatter` | `tx81.nchw2nhwc` |
| --- | --- | --- |
| 硬件单元 | DMA/CGRA gather-scatter | TDMA（`RcsDataMove::Nchw2nhwc`，opcode 129） |
| 粒度 | 每块 `bytes` 字节，3D stride/iteration | 整张量，按 `c_width` 分块 |
| 输入布局 | 任意 row-major / strided | 源的最内层 `W` 必须已按 `c_width` 分块并 padding |
| 支持余数块 | 是（单独一次拷贝） | 仅整块；余数仍需 gather-scatter |
| 任意非 channel 维 | 是 | 否，`W` 必须是 4/8/16/32/64（int8 另含 128） |
| 同步 | 异步入口需 gap barrier；同步入口自带 `RcsWaitfinish` | 异步；无完成等待 |
| 生产状态 | 使用中 | **未启用**（会触发 TDMA 超时） |

## 2. `tx81.gatherscatter`（生产路径）

- 语义：按 3D `(src_stride, src_iter)` / `(dst_stride, dst_iter)` 逐块拷贝，
  每块 `bytes` 字节。SPM 内地址由 lowering 直接给出。
- CRT：`__GatherScatter`（同步，末尾 `RcsWaitfinish`）与
  `__GatherScatterAsync`（异步，需要 barrier pass 的 gap barrier）。
  默认走异步入口（`TSM_ASYNC_GATHER_SCATTER=1`）。
- 当前用途：
  - int8 GEMM 的 native-layout 物化（转置 A / 行主序 B），学 1 字节块；
  - channel norm / dechannel 的余数块与早期实现；
  - reduce 结果压缩、`__Memcpy` 等。
- 优点：任意 dtype、任意 extent（含余数）、任意 stride，正确性已由全套设备
  用例覆盖。
- 代价：1 字节块时逐元素搬运；int8 native-layout 物化在 32 KiB 规模约
  **+53 µs**（见 §4 实测）。
- 不能替代 blocked staging（2026-11-16 探针）：它虽然有独立的源/目的
  stride，但源侧仍是 64 个 f16（128 B）的行 run，实测 2048³ tile
  (256,512,512) 从 0.9964 ms 退化到 7.2882 ms，且 `iter_h=256/512` 的
  大迭代数下结果错误（NaN，疑似迭代计数字段宽度不足）。见
  `tsm_mlir_tx81_spm_lifetime.md` 的 P2b 探针。

## 3. `tx81.nchw2nhwc`（实验路径，未启用）

### 3.1 指令语义（来自厂商实现与仿真模型）

- CRT：`crt/lib/Tx81/nchw2nhwc.c` → `RcsDataMove::Nchw2nhwc`
  （`instr_rcs1/src/instr_adapter.c:2725`，模板 `:2626`）。
- 功能模型：`tile-sim/src/cgra/cgra_tensor_function_impl.cpp:3090`
  `CGRATensor_DataMoveOp_T_T_nchw2nhwc`；分派在
  `cgra_tensor_function.cpp:1183` `CGRATensor_Reshape_ops`。
- **只使用 `src_TFR`（源形状）**：目标布局完全由源形状推导，`dst_shape`
  只用于计算 `dst_end`，不参与语义。
- `c_width = 128`（int8）/ `64`（16/32-bit）；`tier(x)` 为
  4/8/16/32/64/128 的向上取整（`get_hw_c0`，`impl.cpp:62`）。
- 源布局（`get_tensor_idx`，`impl.cpp:48`）：

  ```text
  w_hw = (w / c_width) * c_width + tier(w % c_width)
  源 = [w_hw / c_width][C][H][c_width] + 余数块
  每 batch = align_batch_size(c * h * w_hw)     // 2048 bit = 256 B 向上取整
  目标 = [c / c_width][H][W][c_width] + 余数块
  ```

- `shape2size`（`instr_adapter.c:44`）按 `n*h*w*c` 计算声明的
  `src0_end`/`dst_end`，**没有计入 `w_hw`/`align_batch_size` 的 padding**；
  厂商源码此处留有 TODO：“没有考虑对齐问题，可能是有问题的”。形状不合规时
  实际访问会越过声明的 end。

### 3.2 对 GEMM 物化的适用条件

GEMM 物化的源是 row-major `[K, W]`（`K` 为 channel，`W` 为 M 或 N）。
把它按 `src_shape = [K/128, 1, W, 128]`、`dst_shape = [K/128, 128, 1, W]`
传入时，只有：

```text
W ∈ {4, 8, 16, 32, 64}（int8 另含 128）且 K % 128 == 0（用于整块部分）
```

硬件期望的源布局才恰好等于 row-major。其它宽度（72/96/100/256 等）硬件会按
`W` 分块/padding 读取，row-major 源被误读，同时声明的 end 偏小，可能越界。
余数 K 块仍由 gather-scatter 处理。

实测有效/无效宽度矩阵（device 24/26/28，逐元素与 blocked 布局比较）：

| dtype | 可用于 row-major 源 | 不可用 |
| --- | --- | --- |
| int8 | 16 / 32 / 64 / 128 | 100 |
| f16 | 4 / 8 / 16 / 32 / 64 | 72 / 96 / 100 / 128 / 256 |
| f32 | 16 / 64 | 100 |

### 3.3 性能（微基准）

device 26，int8 `K=512, W=64`（32 KiB），100 次 launch 中位数：

| 模式 | 中位数 | 说明 |
| --- | --- | --- |
| 对照（RDMA+WDMA） | 138.7 µs | 无布局拷贝 |
| gather-scatter | 191.8 µs | 物化额外约 53 µs |
| nchw2nhwc | 138.5–140 µs | 物化开销≈0 |

### 3.4 可靠性

- 隔离微基准（手工 MLIR + 单条变换）在合规形状上累计约 3000 次 launch
  通过；但集成进 GEMM 管线后复现了硬件超时：

  ```text
  xid=12 category=XID_NPU_ERROR eid="0x0D00C005"
  detail="NPU LSU TDMA Timeout" action="RESET_BM"
  xid=14 category=XID_AP_ERROR eid="0x0F00000B"
  detail="AP Kernel Run Timeout" action="RETRY_REQ"
  ```

- 首次事故由**错误 ABI/形状**的调用触发（把同一形状当作源/目标，源被当成
  W-blocked 布局），TDMA 卡死并挂住设备；此后在合规形状的压测中也出现过
  间歇性挂死。
- 厂商 wrapper 没有任何完成等待；`RcsWaitfinish` 检查的是全局 CSR
  task-status，未必覆盖单条 TDMA 描述符。`GR_TD_CONTROL_ADDR` 的
  `cmd_valid`（bit 12）在 `RcsExecute` 后即已清零，不能用作完成判定。
- 结论：在厂商确认正确的完成语义与源布局契约前，**不接入生产管线**。

### 3.5 组合压测：最小触发组合

为定位集成挂死的最小条件，用 `dev_dbg/gemm/probe_dma_compose.py` 在同一内核
里逐级叠加（int8，K=150，M=N=16，余数 22 → c0=32）：

| 实验 | 内核内容 | 结果 |
| --- | --- | --- |
| a | RDMA → `nchw2nhwc` → barrier → WDMA | 50 次通过，结果正确 |
| gs | RDMA → `gatherscatter`（CGRA）→ barrier → WDMA | 50 次通过 |
| tt | RDMA → `nchw2nhwc` → `nchw2nhwc` → barrier → WDMA | 50 次通过 |
| b | RDMA → `nchw2nhwc` → 余数 `gatherscatter` → barrier → WDMA | **挂死** |
| b′ | b，但在变换与 gather-scatter 之间插入 barrier | **仍然挂死** |
| mc | `nchw2nhwc` → `memcpy`（CRT 用 CGRA gather-scatter 实现，目标为另一个 buffer） | **挂死** |
| rgs | 余数 `gatherscatter` → `nchw2nhwc`（顺序反过来） | **挂死** |
| rgs′ | rgs，但在两者之间插入 barrier | **仍然挂死** |

控制实验（每次全新进程、单次 launch、重复 8 轮）：

| 实验 | 结果 |
| --- | --- |
| `a`（只有 TDMA） | 8/8 通过，结果正确，设备健康 |
| `gs`（只有 CGRA gather-scatter） | 8/8 通过，结果正确，设备健康 |
| `b`（TDMA + CGRA，**同步** `__GatherScatter`） | 前 2 轮通过；第 3 轮起 launch 变成 ~111 ms 且结果错误，随后设备 DMA 失效 |

结论（根因，范围限定在 `nchw2nhwc`）：

- **触发条件是同一个内核里同时出现 `nchw2nhwc`（opcode 129）和 CGRA
  数据搬运（`gatherscatter`/`memcpy`）**，与先后顺序、barrier、目标
  buffer 无关。
- **不是“gatherscatter 异步”导致的**：`b` 的 lowering 已确认使用同步入口
  `__GatherScatter`（末尾 `RcsWaitfinish`），仍然在数轮后拖垮设备；单独
  运行 CGRA 或单独运行 `nchw2nhwc` 都稳定。
- 现象更像这条 TDMA 指令没有被正确 finalize：混用几次后，后续 launch 的
  DMA 进入 ~111 ms 超时并返回错误数据，最终设备 DMA 失效（AP Kernel Run
  Timeout）。`RcsWaitfinish` 只检查全局 CSR task-status，无法覆盖它的
  完成/收尾。
- 就 `nchw2nhwc` 而言，同类/不同引擎的对照是干净的：两条 `nchw2nhwc`
  连续（tt）、纯 CGRA（gs）、`nchw2nhwc`+RDMA/WDMA（a）都正常；这也
  解释了隔离的 3000 次压测为何通过。
- **范围限制**：以上只证明 `nchw2nhwc` 这一条 TDMA opcode 的问题，不能
  推广到整个 TDMA 引擎。曾尝试用另一个 TDMA opcode（`TensorNom` /
  `T_T_channelnorm`，opcode 也是 TDMA）做对照，但直调 `__TensorNom`
  的内核即使不含任何 CGRA 也会把设备打崩（KCORE internal error），
  该实验无效，需要正式的 op/lowering 或厂商样例才能判断其它 TDMA 指令
  是否也受影响。

因此，只要 GEMM 内核里还保留任何 channel norm / gather-scatter（当前实现
都是 CGRA），`nchw2nhwc` 就无法接入；除非把所有布局操作都换成 TDMA
（如 `TensorNom`）并确认 TDMA 与 NE 的共存，或由厂商修复两个引擎的
调度/完成语义。

## 4. 选型决策

| 场景 | 路径 |
| --- | --- |
| int8 转置 A / 行主序 B 物化（任意 M/N、任意 K） | `tx81.gatherscatter` |
| int8 余数 K 块 | `tx81.gatherscatter` |
| channel norm / dechannel 的余数块 | `tx81.gatherscatter`（或 CRT channel norm） |
| float 32-bit 通道布局 | CRT `__ChannelNorm` |
| 合法宽度的整块 TDMA 变换 | 仅实验/复现，不进入编译器输出 |
| 分块 GEMM 的 tile staging / 写回 | `tx81.rdma4d` / `tx81.wdma4d`（§7） |
| 全连续区域拷贝（含整块） | `tx81.rdma1d` / `tx81.wdma1d` |

## 5. 复现与探针

`dev_dbg/gemm/`：

- `probe_nchw2nhwc.py` — 手工 tx81 MLIR：RDMA → 变换 → WDMA，支持
  `copy`/`nchw`/`sentinel`/`dualfill`/`ramp` 模式与 `PROBE_SRC_SHAPE`/
  `PROBE_DST_SHAPE` 覆盖；
- `probe_raw_launch.py` — 验证手工 MLIR 的编译/launch 路径；
- `bench_native_layout.py` — 三种模式（none/gather-scatter/nchw2nhwc）的
  计时与结果校验；
- `probe_native_layout_lowering.py` — 查看 int8 GEMM lowering 选择的拷贝路径。

## 6. 后续工作

1. 向厂商确认 `Nchw2nhwc` 的（a）正确完成判定、（b）源布局契约与
   `shape2size` 未计 padding 的问题、（c）`NPU LSU TDMA Timeout` 的触发条件。
2. 若厂商修正：恢复 `materializeNative` 的条件快路径（宽度为 tier 且
   `K % base == 0`），并在 `InsertBarrier` 中登记为 DMA gap。
3. 在此之前的性能路线仍是：int8 转置/行主序 B 物化走 gather-scatter；
   可评估用硬件 `Nchw2nhwc` 之外的布局变换（如 `TensorNom`）替代。

## 7. `tx81.rdma4d` / `tx81.wdma4d`：分块 GEMM 的 strided 拷贝

`xta.copy_region` 代表"从一个 row-major 缓冲区里取一块矩形，放进 SPM 上连续的
tile（或反向）"。默认 lowering 把它压成**一条** 4-D DMA 描述符
（`tx81.rdma4d` / `tx81.wdma4d` → CRT `__Rdma4d` / `__Wdma4d`），这是分块
GEMM 里 `T.copy(A[by*bm, k*bk], a)` 和 `T.copy(c, C[by*bm, bx*bn])` 的实现。

### 7.1 契约来源

语义以 `tx81-intrisic` 源码为准（不是仅凭头文件注释）：

- `instr_rcs1/src/instr_adapter.c`：`__set_rdma_config` /
  `__set_wdma_config`（即 `RcsRdma::ConfigStrideIteration`）、
  `__set_rdma_src_dst` / `__set_wdma_src_dst`（即 `AddSrcDst`）、
  `__calc_stride_mem_size`、`__exe_rdma_1d` / `__exe_wdma_1d`。
- `instr_rcs1/include/instr_def.h`：`Ncc_DMA_GR_Param_Regs` 的寄存器字段与
  搬运公式。

### 7.2 调用顺序（强制）

```c
RcsRdmaInstr inst = {I_RDMA, {0,}, {0,}};
rdma->AddSrcDst(&inst, src, dest, fmt);          // 设置 cmd_valid/inter_type/dst/src/format
rdma->ConfigStrideIteration(&inst, elem_count, stride0, iteration0, ...);
RcsExecute(&inst);
```

`ConfigStrideIteration` 会读取 `instr->param.format`（`fmt2size` 与
`src_end`/`dst_end` 都依赖它），所以 **`AddSrcDst` 必须先调用**。CRT 的
`__Rdma4d`/`__Wdma4d` 已按此顺序实现，不要绕过它们直接拼描述符。

### 7.3 字段语义

`ConfigStrideIteration(instr, elem_count, stride0, iteration0, stride1,
iteration1, stride2, iteration2)`：

| 字段 | 单位 | 含义 | 约束 |
| --- | --- | --- | --- |
| `elem_count` | 元素 | 最内层每次搬运的元素数 | > 0；`fmt` 为 bool 时按 8 元素对齐 |
| `stride0/1/2` | **元素** | 对应外层轴的地址步长（非字节） | 不乘 `fmt2size`；仅用于源侧 |
| `iteration0/1/2` | 块数 | 对应外层轴的块数（API 收真实块数） | **必须 ≥ 1**；内部写寄存器时 `-1` |
| `fmt` | — | Data_Format（f16=2、bf16=3、f32=5、int8=0…） | 由 `AddSrcDst` 设定 |

地址语义（`instr_def.h` 的公式）：

```text
for i in 0..iteration2-1:
  for j in 0..iteration1-1:
    for k in 0..iteration0-1:
      for l in 0..elem_count-1:
        dst[l + elem_count*k + elem_count*iteration0*j + elem_count*iteration0*iteration1*i]
            = src[l + k*stride0 + j*stride1 + i*stride2]
```

要点：

- **目的端连续打包**：整体搬运量恒为
  `iteration0 * iteration1 * iteration2 * elem_count` 个元素，与 stride 无关。
  因此"一边连续、另一边带 stride"是这条指令唯一的形态。
- **stride 只作用于源侧**（公式里只有 `src[...]` 用 stride）。RDMA 是
  源=DDR、目的=SPM；WDMA 是源=SPM、目的=DDR（见 7.4）。
- **iteration 是真实块数**，不是 count-1。`__set_rdma_config` 里
  `instr->param.iterationN = iterationN - 1` 才写入寄存器。

### 7.4 方向与地址字段

| CRT 入口 | `param.src` | `param.dst` | 用途 |
| --- | --- | --- | --- |
| `__Rdma4d(dest, src, ...)` | DDR 源地址 | SPM 目的地址 | DDR → SPM（staging） |
| `__Wdma4d(dest, src, ...)` | SPM 源地址 | DDR 目的地址 | SPM → DDR（写回） |

`AddSrcDst(instr, src, dst, fmt)` 的第 2 个参数写入 `param.src`，第 3 个写入
`param.dst`；CRT 的两个入口都是 `AddSrcDst(src, dest)`，因此调用方只需按
`(dest=SPM, src=DDR)`（RDMA）或 `(dest=DDR, src=SPM)`（WDMA）传参。
地址本身是**字节地址**（`src_end`/`dst_end` 用 `fmt2size` 换算）。

### 7.5 未使用轴必须填 `(0, 1)`

一个 2-D tile 只需要一对 `(stride, iteration)`，另外两对必须填
`stride = 0, iteration = 1`。原因是 `__calc_stride_mem_size` 只在
`iteration > 1` 时把该轴计入地址范围，而 `iteration = 0` 会在
`__set_rdma_config` 里变成 `0 - 1 = 0xFFFFFFFF` 块。

**踩坑记录（2026-11-12，设备 25）**：最初实现把多余轴填成 `(0, 0)`，一跑到
tiled GEMM 就把卡打挂：

```text
NPU SPM DBE ECC Error   (xid=12, 0x0D00C109)
NPU LSU RDMA Timeout    (xid=12, 0x0D00C004, RESET_BM)
AP Kernel Run Timeout   (xid=14, 0x0F00000B)
```

改成 `iterations = [rows, 1, 1]`、`strides = [row_pitch, 0, 0]` 后，设备 23
上 128x128x256 / 256x256x256（原崩溃配置）/ 512x512x512 全部与 CPU 参考一致，
f16、bf16、f32 均通过。

### 7.6 分块 GEMM 的映射

对 tile `A[by*bm .. by*bm+bm, k*bk .. k*bk+bk]`（A 为 `[M, K]` row-major）：

| 描述符项 | 取值 |
| --- | --- |
| `elem_count` | `bk`（最内层 K 方向元素数） |
| `stride0` | `K`（A 的行间距，元素） |
| `iteration0` | `bm`（行数） |
| `stride1/iteration1` | `0 / 1` |
| `stride2/iteration2` | `0 / 1` |
| 源地址 | `A_base + (by*bm*K + k*bk) * elem_bytes` |
| 目的地址 | SPM tile 基址（256 B 对齐） |

输出 `T.copy(c, C[by*bm, bx*bn])` 是镜像：`elem_count = bn`、`stride0 = N`、
`iteration0 = bm`，走 `__Wdma4d`。逐行 3 个外层轴都支持；超过 3 个外层轴
（rank > 4）会被 lowering 拒绝。

### 7.7 与 1-D DMA 的关系

- 全连续区域（含整块拷贝）仍走 `tx81.rdma1d`/`wdma1d`，不生成描述符。
- 早期为了绕开上述 bug 曾默认"每行一条 1-D DMA"（等价于 CRT 的
  `__RdmaVectorize` 回退）。现在默认回到 4-D 描述符；逐行模式保留为
  `TSM_STRIDED_DMA_ROWS=1`（pass 选项 `strided-dma-rows`），并计入 kernel
  cache key，用于 A/B 与故障诊断。
- 4-D 描述符每个 tile 只需一条命令，逐行则要 `rows` 条命令，后者在
  大 tile 上多出可观的命令下发开销；`__RdmaVectorize` 在 rank<4 时也是
  逐行的，所以这是 4-D 路径的实际收益来源。

### 7.8 复现与测试

- 最小单例：`dev_dbg/gemm/probe_tiled_gemm.py`
  （默认 128x128x256、tile 64³，可 `--m/--n/--k/--bm/--bn/--bk/--dtype`）。
  先用它验证描述符，再放整套，避免一次打挂整机。
- lowering：`test_emit_tiled_gemm_regions`、`test_lower_tiled_gemm_strided_dma`
  （断言 `iterations = [128, 1, 1]`、`strides = [256, 0, 0]`）、
  `test_lower_tiled_gemm_crt_calls`。
- 设备：`test_tiled_gemm_device`（f16/bf16/f32 + 128x128x256）。
