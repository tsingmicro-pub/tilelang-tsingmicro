# TSM MLIR TX81 GEMM 约束

本文记录 T4 GEMM 的硬约束与调研结论，供实现和后续维护查阅。只写**已确认**的结论；
未确认项明确标为 TBD/未知，不用猜测填充。

状态：T4.0 调研完成（2026-11-04）；T4.1a 最小 GEMM 已实现并在设备验证
（2026-11-04）；T4.2 四种转置组合已实现并在设备验证（2026-11-04）；
T4.3a 累加（`clear_accum=False`）已实现并在设备验证（2026-11-04）；
T4.1b K > 64（K = 128/256，经 ChannelNorm 重排 A）已实现并在设备验证
（2026-11-04）；T4.1c N > 64（N = 128/256，经 ChannelNorm 重排 B、
DechannelNorm 还原 C）已实现并在设备验证（2026-11-04）；T4.4a M 扩展到
256（M = 128/256，非 channel 轴、无新增 layout 变换）已实现并在设备验证
（2026-11-04）；T4.3b K/N 扩展到 512/1024（沿用既有 channel-norm 路径，
CX 最大 16）已实现并在设备验证（2026-11-04）；T4.4b 转置与 K/N > 64
组合（按每个操作数自己的 channel 轴决定是否 norm）已实现并在设备验证
（2026-11-04）。

## 1. TileLang 前端形态（已确认）

`T.gemm` 产生 `tirx.call_intrin("handle", "tl.tileop.gemm", ...)`，参数槽位：

| 槽位 | 内容 |
| --- | --- |
| 0 | `tl.region(A, read)` |
| 1 | `tl.region(B, read)` |
| 2 | `tl.region(C, write)`（`clear_accum=False` 时为 rw） |
| 3 | `transpose_A` bool |
| 4 | `transpose_B` bool |
| 5 | **M** |
| 6 | **N** |
| 7 | **K**（注意是 M,N,K，不是 M,K,N） |
| 8 | policy（Square=0 / FullRow=1 / FullCol=2，TX81 忽略） |
| 9 | `clear_accum` bool |
| 10 | mbarrier 占位（int32 0） |
| 11/12 | C tile 的行/列偏移 |

- `annotations` 为 `{}`；TX81 pipeline 只做 BindTarget + device calling_conv，前端不会插入 layout 注解。
- A/B/C 必须 ≥2-D 且所有 leading dim 为 1；M/N/K 必须是静态 `IntImm`。
- 当前 emitter 对 `tl.tileop.gemm` 直接报 `EmitError`。

## 2. `__Gemm` ABI（已确认）

```
__Gemm(srcA, srcB, srcBias, dst, int32_t *dims, enPsum, psum,
       enTransA, enTransB, batchA, batchB, reluMode, enBias,
       enNegScale, negScale, enPosScale, posScale, srcFmt, dstFmt)
```

- `dims = [M, K, N]`（逻辑 GEMM 维度），K 1..16384，M/N uint16，batch 1..4096。
- `psum`（partial sum）：累加器 C 在 SPM 中的地址，指向先前的部分和；
  `enPsum` 是“启用部分和累加”的布尔标志。
  - `enPsum = true`：引擎读取 `psum` 处的旧值并累加（`C += A·B`）；
  - `enPsum = false`：覆盖写（`C = A·B`）。
  - 参考实现与本后端都把 `psum` 设为 `dst`，即原地累加；映射为
    `enPsum = !clear_accum`。
- `enTransA` 与 TileLang `transpose_A` **同极性**。
- `enTransB` 与 TileLang `transpose_B` **反极性**：引擎原生右操作数是 `[N,K]`；
  B 存 `[K,N]` → `enTransB=true`，B 存 `[N,K]` → `false`。
- 未使用参数：`srcBias = dst`（`enBias=false`）、`negScale = posScale = 0`、
  `batchA = batchB = 1`、`reluMode = 0`。
- 格式：INT8=0, INT16=1, FP16=2, BF16=3, INT32=4, FP32=5, TF32=6；
  srcFmt 取 A/B 类型（f32 输入映射为 TF32），dstFmt 取 C 类型（f32 累加为 5）。
- 本仓库已新增 `xta.gemm` / `tx81.gemm` / `__Gemm` lowering（T4.1a）；
  `enPsum`、`enTransA == transpose_A`、`enTransB == !transpose_B` 与 dims 顺序
  已在该实现中落地，并在设备上验证（T4.2 验证了转置极性）。

### clear_accum 语义

`T.gemm(a, b, c, clear_accum=...)` 控制写入前是否清零累加器：

| 取值 | 语义 | TX81 映射 |
| --- | --- | --- |
| `True` | 覆盖写：`C = A · B` | `enPsum = false`，引擎直接写新结果 |
| `False` | 累加：`C = C + A · B` | `enPsum = true`，`psum = dst`，先读旧 C |

- TIRX 中该标志位于 `tl.tileop.gemm` 的槽位 9；后端映射为
  `enPsum = accumulate = !clear_accum`。
- `psum` 始终等于 `dst`。
- `clear_accum=False` 要求 C 已有有效初值；未初始化会读到垃圾值。
- 典型用途是 K 分块：首块 `clear_accum=True`，后续块 `clear_accum=False` 累加。
- 实现状态：T4.3a 已实现并设备验证 `False` 累加路径；`enPsum` 与 `psum`
  的映射已确认。

## 3. Channel 轴与对齐（已确认）

channel 轴 = **缓冲区实际存储的最后一维**；引擎没有 stride 寄存器，隐式布局为
NHWC 风格的 `(C/align, X, align)`：

| 操作数 | 无转置时 channel | 转置后 channel |
| --- | --- | --- |
| `A[M,K]` | K | `A^T [K,M]` → M |
| `B[K,N]` | N | `B^T [N,K]` → K |
| `C[M,N]` | N | — |

- 对齐基数：16/32-bit 为 **64**，int8 为 **128**。
- channel 必须是 **2 的幂且 ≥4**；`C < 4` pad 到 4；`C > alignBase` 拆成
  `alignBase` 块加余数（参考实现的 channel norm）。
- **当 channel extent ≤ alignBase 时，`(1, X, C)` 的分块布局与普通 row-major
  字节完全一致，不需要 ChannelNorm 拷贝。**
- M（A/C）和中间维不是 channel，无对齐要求。
- 无转置时 K（A）和 N（B/C）都受约束；转置会移动受约束的轴。

### 3.1 SPM 基址对齐：GEMM 操作数与 scratch 必须 256B

这一条与 §3 的 channel 对齐（64 / int8 128）是两回事：channel 对齐决定
row-major 与 blocked 布局是否重合；SPM 基址对齐是 NE 访存端口与 SPM bank
的硬约束，两者正交。

- 硬件依据：SPM 每个 bank 是 2048 bit = **256 B**，端口一拍只发一个地址、
  一拍数据也是 2048 bit，因此一次 SPM 访存的原子就是 256 B 的 bank word。
  - 《TX81芯片用户手册 V1.0》§6.1.1.9 SPM1：`Memory 划分为 8 个 bank`、
    `Bank 位宽 2048bit`、`Bank 访问策略为地址 LSB interleaving 访问`；
    §6.1.1.9.3 MEM 协议：`每个时钟周期只传输一个 SRAM 地址`、
    `写 port 中每个时钟周期只传输一个写数据`；§6.1.1.8 LSU：
    `AXI 接口和 SPM 接口数据位宽均为 2048bit`；§6.1.1.7 NE：4R + 1W。
  - SCT Datasheet：`SPM缓存由 8 个独立的位宽为 2048bit 的 memory bank ...`
    `遵循低位交织原则（LSB interleaving）`；PMU 按 256B 为单位统计端口
    访问；DTE 地址寄存器要求 `读写地址不能有在 256B 粒度上的 overlap`，
    并注明 `读写地址均为 256Byte 对齐，可获得更高效率（建议）`。
  - 逐条的 NE 寻址约束写在外部《Neural Core Neural Engine function spec》
    中；Triton tsingmicro 后端把它固化为 256B：
    `AllocateSharedMemoryPass.cpp:55` 对 `mk.dot` / reduce 的操作数
    `setAlignment(256)`，注释为 `TX8 gemm instructions require 256-byte
    alignment for shared memory operands`，随后 `Allocation.h:131` 用
    `alignTo(offset, alignment)` 分配 offset。
- 设备实测（device 24，f16/bf16，CPU f32 参考，`atol=1e-3`）：
  - A 与 C 在 64/128/192 B 偏移下全部算错，256 B 偏移全部正确；
  - B 在 16³ 下 64 B 偏移仍然正确，但 **64x64x64 在 64 B 偏移下算错**：
    B 的 64 B 容忍与形状相关，不是可靠规则；
  - 在 A/B/C 之后放一个 64 B 缓冲、把 scratch 起点整体后移 64 B：
    A scratch、B scratch、B+C scratch 三种组合全部算错，同一布局不移位
    时全部通过；
  - 4x4x4 GEMM（A = 32 B、B = 32 B、C = 64 B）在 64 B 对齐下静默算错，
    16³（512/1024 B）恰好落在 256 B 边界上所以一直没暴露。
- 规则（以"任何形状都不出现静默错误"为准）：
  - **所有被 `__Gemm` 读写的 SPM 指针（A、B、C/psum）以及所有
    channel-norm scratch（A/B/C）一律按 256 B 对齐。**
  - 不做按操作数或形状的 64 B 特例：目前没有可靠的编译期谓词能区分
    "能容忍 64 B"的场景，B 的形状相关性已经说明这种特例不安全。
  - 对齐代价是每个缓冲最多浪费不到 256 B（3 MiB SPM 内可忽略），
    换来的是与形状无关的正确性。
  - 实现落点：emitter 把 GEMM 相关 alloc 的 `alignment` 提到 256；
    `xta-spm-allocate` 的 `gemm_a/b/c_scratch` 预留按 256 对齐；
    分配完成后断言 GEMM 操作数与 scratch 的 `offset % 256 == 0`，
    防止后续改动重新引入静默错误。
  - 回归用例：4³、8³、16³；C 前放 64 B 小缓冲；A/B/C 之后放 64 B 缓冲
    以移动 scratch；64³ 且 B 偏移 64 B。
- 实现状态（T4.5，2026-11-05 完成）：
  - `tilelang/tsingmicro/emit/emitter.py` 的 `_alignment` 返回
    `max(data_alignment, 256)`，所有 SPM 分配至少 256 B；
  - `xta-spm-allocate` 的 `gemm_a/b/c_scratch` 预留按 256 B 对齐；
  - 分配后逐个检查 `xta.gemm` 的 A/B/C `offset % 256`，不满足时直接
    报错（例如 `gemm B offset 64 must be 256-byte aligned (SPM bank
    word)`），不会静默使用错位操作数；
  - 设备验证（device 24）：4³、8³、16³、64³；C 前 64 B bias（含
    add-bias epilogue）；A scratch、B scratch、B+C scratch 起点后移
    64 B 三种组合，全部通过。上述用例在修复前分别复现了静默算错。

## 4. 最小可用配置（T4.1a）

推荐：

- `A_shared (64,64) f16`、`B_shared (64,64) f16`、`C_fragment (64,64) f32`；
- 无转置，单 `T.Kernel(1)`；
- `T.gemm(a, b, c, clear_accum=True)`（→ `enPsum=false`，全新写入）；
- `T.copy(c, C_global_f32)`。

理由：M=N=K=64 时三个操作数的 row-major 与 blocked 布局一致，channel 恰好 64，
无需 ChannelNorm；16³ 也合法（16 是 ≥4 的 2 的幂）。

T4.2 转置支持：

- `transpose_A` / `transpose_B` 四种组合均支持；存储布局为
  `A = [M,K]` 或 `[K,M]`、`B = [K,N]` 或 `[N,K]`、`C = [M,N]`；
- channel 轴随转置移动：A 为 K（转置后 M），B 为 N（转置后 K），C 恒为 N；
  verifier 与 emitter 都按操作数报错（例如 `B channel axis N = 100`）。

T4.3a 累加支持：

- `clear_accum=True`（`enPsum=False`）覆盖写；`clear_accum=False`
  （`enPsum=True`，`psum=dst`）读取旧 C 并累加。
- 典型用法：同一 C fragment 上先做一次 `clear_accum=True`，再做若干次
  `clear_accum=False`；也可以先把初值 copy 进 fragment 再累加。
- `clear_accum=False` 时 C 必须有有效初值，否则读到垃圾值。

当前限制：M/N/K 均为 `[4,16384]` 内的任意值（NE 指令上限 16384，
T4.4c/T4-E 取消了对齐/2 的幂约束）；M 是非 channel 轴，不需要对齐或
重排，只是 A/C 缓冲区变大。是否 channel norm 由每个操作数自己的 channel
extent 决定（T4.4b）：A 为 K（转置时 M），B 为 N（转置时 K），C 恒为 N；
extent 正好等于对齐档位（4/8/16/32/64）时直通，其它 extent 经 channel
norm（整块 + padding 余数块），C 在需要时 dechannel。因此转置可以与任意
K/N 组合。忽略 policy；`enTransA` 同极性、`enTransB` 取反；dims 传
`[M,K,N]`。SPM 容量不足时 `xta-spm-allocate` 报出请求字节数与容量，
不会溢出。

T4.1a / T4.2 设备结果（device 24，CPU 参考，输入为小整数以保证 f16/bf16
精确，`atol=1e-3`）：

- f16 64x64x64、f16 16x16x16、f16 32x16x64、bf16 64x64x64 均通过，
  f32 累加结果精确；非方阵用例确认 dims 顺序为 `[M,K,N]`；
- f16 32x16x64 的四种转置组合（none / A / B / A+B）全部通过，
  bf16 32x16x64 的 A+B 组合也通过；CPU 参考按存储布局做
  `a_host.float().T @ b_host.float().T` 计算；
- 说明在 channel = {M,K,N} ∈ {16, 32, 64} 时，引擎隐式 blocked 布局与
  row-major 一致，无需 ChannelNorm，转置不改变这一结论；
- `enPsum` 取 `!clear_accum`：`clear_accum=True` 时 `enPsum=0`；
- 转置极性在设备上确认：`enTransA == transpose_A`、
  `enTransB == !transpose_B`。

T4.3a 设备结果（device 24，f16 16x16x16，CPU 参考，`atol=1e-3`）：

- 同一 C fragment 连续两次 GEMM（先 `clear_accum=True`，再
  `clear_accum=False`）结果等于 `A1·B1 + A2·B2`；
- 先把 `C_in` copy 进 fragment 再 `clear_accum=False` 累加，结果等于
  `C_in + A·B`；
- lowering 中确认 `en_psum = 0`（覆盖）与 `en_psum = 1`（累加），
  且 `psum = dst`。

T4.1b K > 64 支持（K = 128 / 256，A 不转置）：

- 引擎对 A 的隐式布局是 `(K/64, M, 64)`，而 `A[M,K]` 是 row-major；因此
  `xta-spm-allocate` 在 SPM 中为每个 K > 64 的 GEMM 预留 `M*K` 个元素，
  记为 `gemm_a_scratch`，`xta-to-tx81` 随后生成内部操作
  `tx81.channel_norm`（A 映射为 NHWC `n=1, h=1, w=M, c=K`），再插入一个
  barrier，最后让 `__Gemm` 的 srcA 指向该 blocked scratch。
- `tx81.channel_norm` 不做 xta 层暴露，只作为 GEMM lowering 的内部细节；
  它 lowers 到 CRT `__ChannelNorm(src, dst, n, h, w, c, c0_align, bit_width)`。
- K = 128/256 都是 64 的倍数，故余数块宽度 `c0_align = 0`；`bit_width` 为
  元素位宽（f16/bf16 为 16）。
- 限制（T4.4b 已取消）：K > 64 时 `transpose_A`/`transpose_B` 均拒绝（转置
  会把大 channel 轴移到 M 或 K，需要额外的 ChannelNorm）；K <= 64 保持
  无 scratch 的直通路径。T4.4b 改为逐操作数判断并支持所有转置组合。
- 设备结果（device 24，f16，CPU 参考，`atol=1e-3`）：16x16x128、
  64x64x128、64x64x256 全部通过；K = 16/64 与四种转置用例结果不变；
  lowering 中确认 `tx81.channel_norm`、`shape = [1, 1, M, K]`、
  `c0_align = 0`、`bit_width = 16` 以及 `llvm.call @__ChannelNorm`。

T4.1c N > 64 支持（N = 128 / 256，K 与 M 规则不变，A/B 不转置）：

- 引擎对 B 的隐式布局是 `(N/64, K, 64)`，对 C/psum 是 `(N/64, M, 64)`；而
  `B[K,N]`、`C[M,N]` 是 row-major。因此 N > 64 时：
  1. `xta-spm-allocate` 为每个 GEMM 预留 `K*N` 个元素的 B scratch
     （`gemm_b_scratch`）和 `M*N` 个元素的 f32 C scratch（`gemm_c_scratch`）；
     K > 64 时同时保留 `gemm_a_scratch`。
  2. `xta-to-tx81` 生成 `tx81.channel_norm`（B 映射为 NHWC
     `n=1, h=1, w=K, c=N`）把 B 重排进 B scratch；`__Gemm` 的 dst 与 psum
     都指向 C scratch，因此引擎把累加器写在 blocked C 布局上。
  3. GEMM 之后生成 `tx81.dechannel_norm`（C 映射为 NHWC
     `n=1, h=1, w=M, c=N`）把 blocked C 还原到 row-major C fragment，再
     接前端原有的 `T.copy(c, C)`。
  4. barrier：所有 channel norm 之后、GEMM 之前一个；GEMM 之后、dechannel
     之前一个；dechannel 之后一个，保证后续 copy 读到已完成的数据。
- `tx81.dechannel_norm` 与 `tx81.channel_norm` 一样是 GEMM lowering 的内部
  细节，lowers 到 CRT `__DechannelNorm(src, dst, n, h, w, c, c0_align,
  bit_width)`。
- N = 128/256 都是 64 的倍数，故 `c0_align = 0`；B 的 `bit_width` 为 16
  （f16/bf16），C 的 `bit_width` 为 32（f32 累加器）。
- 累加（`clear_accum=False`）与参考实现一致地保留 psum 布局：GEMM 前先用
  `tx81.channel_norm`（`bit_width = 32`）把 row-major C fragment 重排进
  C scratch，再以 `enPsum = true`、`psum = C scratch` 原地累加；因此
  `clear_accum=True/False` 在 N > 64 时都支持，不需要拒绝。
- 限制（T4.4b 已取消）：N > 64 时 `transpose_A`/`transpose_B` 均拒绝（转置
  会把大 channel 轴移到 M 或 K）；K > 64 与 N > 64 可以同时出现（A 和 B
  各自 ChannelNorm）。`N <= 64` 的路径（含 K > 64）不生成任何 B/C scratch
  或 dechannel 操作。T4.4b 改为逐操作数判断并支持所有转置组合。
- 设备结果（device 24，CPU 参考，`atol=1e-3`）：f16 16x128x16、
  64x128x64、16x128x128（K > 64 且 N > 64）、64x256x64，bf16 16x128x16，
  以及 N = 128 的两类累加用例全部通过；N = 16/64、K = 128/256、四种
  N <= 64 转置与 N <= 64 累加用例结果不变；lowering 中确认
  `tx81.channel_norm` / `tx81.dechannel_norm`、
  `shape = [1, 1, K, N]` 与 `[1, 1, M, N]`、`c0_align = 0`、
  `bit_width = 16/32` 以及 `llvm.call @__ChannelNorm` /
  `llvm.call @__DechannelNorm`。

T4.4a M > 64 支持（M = 128 / 256）：

- M 是 A/C 的非 channel 轴，引擎没有 stride 寄存器也不影响它：增大 M 只让
  A `[M,K]` 与 C `[M,N]` 缓冲区变大，不引入任何 ChannelNorm/DechannelNorm。
  K > 64、N > 64 的路径不变（分别重排 A 与 B/C），可与大 M 同时使用。
- verifier 与 emitter 把 M 的合法范围从 `[4,64]` 扩到 `[4,256]`（仍为
  2 的幂）；转置时 channel 轴仍是 M（`transpose_A`）或 K（`transpose_B`），
  其限制保持 `[4,64]` 不变。
- SPM：`xta-spm-allocate` 逐缓冲区检查容量，并覆盖新增的 A/C 与 B/C scratch；
  超限时报告请求字节数、容量（以及 GEMM 的 M/N/K），不会写出越界 offset。
  上限由具体形状决定：T4.4a 时 M=N=K=256（N > 64 的 scratch 全开）约
  0.9 MiB；T4.3b 扩展 N/K 后，例如 M=16,N=1024,K=16 约 0.19 MiB 合法，
  而 M=256,N=1024,K=1024 的 shared A/B/C 已超过 2.8125 MiB 可用容量。
- 设备结果（device 24，f16，CPU 参考，`atol=1e-3`）：M=128（N=16,K=16 与
  N=64,K=64）、M=256（N=16,K=16）以及与 N > 64 组合的
  128x128x16 全部通过；原有 M <= 64 用例与四种转置用例结果不变。
- lowering 中确认大 M 用例不产生 `tx81.channel_norm`/`tx81.dechannel_norm`
  （N > 64 组合只产生 B/C 所需的那两个），`dims` 仍为 `[M,K,N]`；
  M = 512 在 emitter 层按范围拒绝。

T4.3b K/N 扩展到 512/1024（沿用既有 channel-norm 路径）：

- verifier 与 emitter 把 N/K 的合法范围从 `[4,256]` 扩到 `[4,1024]`
  （仍为 2 的幂）；M 保持 `[4,256]`，转置时 channel 轴的限制保持
  `[4,64]` 不变。范围检查在 emitter 与 `xta.gemm` verifier 两处一致。
- 布局路径不变：K > 64 仍只重排 A，N > 64 仍重排 B 并 dechannel 还原 C；
  K、N 都是 64 的倍数，因此 `c0_align = 0`，blocked layout 的块数
  `CX = K/64`（A）或 `N/64`（B/C）最大为 16。`__ChannelNorm` /
  `__DechannelNorm` 的 `c`、`w` 参数是 `uint16_t`，1024 与 M ≤ 256 都在范围内。
- 不再新增任何尺寸相关的 scratch：A scratch 仍为 `M*K` 个元素，
  B scratch 仍为 `K*N` 个元素，C scratch 仍为 `M*N` 个 f32。容量由
  `xta-spm-allocate` 的逐 tile 峰值检查负责：放不下的组合（例如
  M=256,N=1024,K=1024 的 shared A/B/C 合计 3,670,016 字节 > 2,949,120）
  在编译期报出请求字节数与容量，不会启动。
- N/K > 1024（如 2048）在 emitter 层按范围拒绝；M > 256 仍按范围拒绝。
- 设备结果（device 24，f16，CPU f32 参考，小整数输入，`atol=1e-3`）：
  M=16,N=16,K=512 与 K=1024（A channel norm，CX=8/16）、M=16,N=512,K=16、
  M=16,N=1024,K=16（B norm + C dechannel，CX=8/16）、以及组合
  M=16,N=512,K=512 全部通过；原有 K/N ≤ 256 与转置用例结果不变。
- lowering 中确认大 K/N 用例的 `tx81.channel_norm`/`tx81.dechannel_norm`
  shape 为 `[1,1,M,K]`、`[1,1,K,N]`、`[1,1,M,N]`，`c0_align = 0`，
  `bit_width = 16/32`，`dims` 仍为 `[M,K,N]`。

T4.4b 转置与 K/N > 64 组合：

- 是否 channel norm 由**每个操作数自己的 channel extent** 决定，因此
  `transpose_A`/`transpose_B` 可以与 K>64、N>64 任意组合：

  | 操作数 | channel | ≤64（直通） | >64（channel norm） |
  | --- | --- | --- | --- |
  | A | `transpose_A ? M : K` | 直接用 `A`（存储 `[M,K]` 或 `[K,M]`） | NHWC `(w,c)` = `(M,K)` 或 `(K,M)` |
  | B | `transpose_B ? K : N` | 直接用 `B` | NHWC `(w,c)` = `(K,N)` 或 `(N,K)` |
  | C | N | 直接写 `C` | GEMM 写 blocked scratch，再 dechannel `(w,c)=(M,N)` |

- 所有操作数的 c0_align 仍为 0：需要 norm 的 channel extent 都是 64 的
  倍数（M/K/N 是 2 的幂，>64 时必为 64 的倍数）。
- scratch 大小按操作数的**存储元素数**计算，与转置无关：A `M*K`、B `K*N`
  （f16/bf16 各 2 字节），C `M*N` 个 f32。`xta-spm-allocate` 只为实际
  需要 norm 的操作数预留；C scratch 只在 N > 64 时预留，累加时同时作为
  预归一化的 psum。
- verifier 与 emitter 把“K>64/N>64 必须非转置”的整体拒绝替换为逐操作数
  channel 检查：extent 必须是 `[4,64]` 内的 2 的幂（直通）或不超过 1024
  的 64 的倍数（norm）；M/N/K 范围检查保持不变。
- 设备结果（device 24，f16，CPU f32 参考，小整数输入，`atol=1e-3`）：
  - transA K=128,M=16：A channel M=16、B channel N=16，无 norm；
  - transB N=128,K=16：B channel K=16，仅 C dechannel；
  - transA K=128,N=128：A 直通、B channel N=128 norm、C dechannel；
  - transA+transB M=16,K=128,N=128：A channel M=16、B 存储 `[N,K]`
    channel K=128 norm、C dechannel；
  - transB K=128,N=16：A channel K=128 与 B channel K=128 均 norm，
    C 直通；
  - 原先被拒绝的 transA/transB N=128 用例，以及 N=128 的转置累加用例
    全部通过；既有非转置与 K/N≤64 用例结果不变。
- lowering 中逐用例确认 `tx81.channel_norm`/`tx81.dechannel_norm` 的数量
  与 shape（例如 `[1,1,128,128]`、`[1,1,16,128]`）、`dims = [M,K,N]`、
  `enTransA = transpose_A`、`enTransB = !transpose_B`。

T4.4c 余数通道（`c0_align != 0`）：

- channel extent 不再是 2 的幂、也不必是 64 的倍数。引擎的隐式布局按
  `getX0X1` 规则把 extent 拆成整块加一个余数块：
  `aligned = (C/base)*base + tier(C%base)`，其中 `tier` 是 4/8/16/32/64
  （int8 可到 128）的对齐档位；余数块宽度 `c0_align = tier(C%base)`，
  为 0 表示整除。
- 直通（row-major）只在一个对齐档位（4/8/16/32/64）时成立；其它 extent
  都走 channel norm，包括 `C <= 64` 但不在档位上的情况（例如 50 → 64、
  6 → 8）以及 `C > 64` 的整块布局。
- `xta-spm-allocate` 按**对齐后**的元素数预留 scratch：
  A `W_A*aligned(C_A)`、B `W_B*aligned(C_B)`、C `M*aligned(N)`，而不是
  存储元素数；`tx81.channel_norm`/`tx81.dechannel_norm` 的 `c0_align`
  参数由 lowering 按同一规则算出。
- `__DechannelNorm` 的余数分支在本仓库 CRT 中修正了两处偏移：源余数块
  起点为 `cx*h*w*base`，目标余数起点为每行 `cx*base`（原实现都写成
  `cx*h*w*base`，只在 `h*w == 1` 时正确）。`__ChannelNorm` 的偏移本来就
  正确。
- 范围（T4-E 扩展后）：M/N/K/channel extent 均为 `[4,16384]`，不再要求
  2 的幂或对齐倍数；对齐后的块数不设 CX 上限（NE 的 `gemm_k` 字段和
  `getX0X1` 布局都支持到 16384），实际容量由逐 tile SPM 检查决定。
- int8 的余数 K 块（T4-E）：native layout 的 128 宽整块之后再加一个
  padding 余数块；`materializeNative` 先对每个整块发一次 gather-scatter，
  再对余数块发一次（`[remainder, W]` → `(1, W, c0)`）。K ≤ 64 时只有余数
  拷贝（cx=0），64 < K < 128 时余数宽度按 128 padding。
- 设备结果（device 24，小整数输入，CPU f32 参考，`atol=1e-3`；int8 用
  精确 int32 参考）：
  - f16 K=100（余数 36 → 64）、K=70（6 → 8）、K=50（→64）、K=1000
    （15 块 + 余数），A/B 两个 channel 同时重排；
  - f16 N=100 / N=70 的 B norm + C dechannel；N=6（cx=0 的余数块）；
  - f16 M=100 转置 A（channel M 余数）以及 M=100,N=100,K=100 全通道余数；
  - bf16 N=70,K=70；f32 N=100,K=100（32-bit channel norm）；
  - 累加：N=70 与 N=100 的两次 GEMM 累加，以及预初始化 C 的余数 dechannel；
  - epilogue：N=70 scale+bias+relu 与 K=100 bias+relu；
  - int8 N=100（K=128/256/512，行主序 B 物化或转置 B norm）；
  - T4-E：f16 M=1024、K=2048/4096、K=1500（→1536）、N=2048、转置 A 的
    M=1020（→1024）；int8 K=50/70/100/150/200/5000，覆盖 norm、行主序 B
    物化、转置 A 物化以及 K ≤ 64 / 64 < K < 128 的余数块。

### Epilogue（T4.6）

- bias / scale / relu 不使用 `__Gemm` 的融合参数（`enBias`、`enNegScale`、
  `enPosScale`、`reluMode`），而是在 `T.gemm` 之后用 `T.Parallel` 在 C
  fragment 上做 tile elementwise：
  `c[i,j] = T.max(c[i,j] + bias[j], 0)`、`c[i,j] = c[i,j] * scale`、
  `c[i,j] = T.max(c[i,j] * scale + bias[j], 0)`。
- 顺序由 NCC 的 SPM busy-bank 依赖检测保证：`__Gemm` 异步下发后，读/写同一
  SPM 区间的 CT 指令在对应 bank 释放前不会发射，因此**不需要显式
  `T.sync_threads()`**，lowering 也不额外插入 barrier。
- 支持范围（device 24 验证）：16³ / 64³、N > 64（epilogue 作用在
  dechannel 还原后的 row-major C 上）、K > 64、四种转置组合；模式覆盖
  relu、bias（内层广播）、标量 scale、逐列 scale、bias+relu 和
  scale+bias+relu。回归见 `test_gemm_epilogue_device`。
- 引擎融合参数**不可用**（K59）：设备探针
  （`dev_dbg/gemm/probe_gemm_fused_epilogue.py`）显示 f16 GEMM 的
  `enBias = 1` 被忽略（输出等于原始 `A·B`），relu 与 bias 同时开启会让
  内核挂死（AP Kernel Run Timeout）；int8 的融合 bias/scale 位于量化路径
  （CRT `SetQuant` 仍是 TODO），且使用整数 scale/bias，无法表达当前的
  f32 逐列 dequant/requant epilogue。因此继续使用 tile 级 CT epilogue，
  不得在 `tx81.gemm` 上开启融合标志。

### T4-A int8（W8A8）基础

- 支持：int8 输入 + int32 累加；`srcFmt = INT8(0)`、`dstFmt = INT32(4)`。
- 布局：int8 只能使用引擎 **native 布局**，即 A 存 `[M, K]`、B 存
  `[N, K]`（TileLang 里调用 `T.gemm(a, b, c, transpose_B=True)`）。
  `transpose_A=True` 和行主序 `[K, N]` 的 B 在 int8 下暂不支持，
  verifier/emitter 会明确拒绝。
- channel：A 与 B 的 channel 都是 K，int8 对齐基数 **128**，因此 Phase A
  要求 K 是 `[4,128]` 内的 2 的幂（直通布局）；C 是 int32，基数 64，
  N > 64 时走已实现的 dechannel。
- 设备结果（device 24，int32 精确参考）：16x16x16、64x64x64、16x16x128、
  16x128x128 全部逐元素相等。
- 关键发现（已用 Triton 交叉验证，device 27）：int8 的限制来自
  **引擎/CRT 的 `trans_src_b=true` 路径**，不是 TileLang 的实现问题。
  - Triton 的 `tl.dot(a, b)`（B 行主序 `[K, N]`）生成的 TXIR 与 TileLang
    完全一致：`src_fmt=0`、`dst_fmt=4`、`trans_src_b=true`，结果同样算错
    （16³、64³、64x64x128）。
  - Triton 改用 native B（B 存 `[N, K]` 后 `tl.trans`）→ `trans_src_b=false`，
    结果逐元素正确。
  - 同形状 f16 的行主序 B（`trans_src_b=true`）在 Triton 和 TileLang 都正确。
  - 因此 f16/bf16 没有这个限制；int8 的 `trans_src_b=true`（以及
    `trans_src_a=true`，TileLang 侧同样失败）是引擎 int8 转置路径的
    限制。CRT `gemm.c` 里 `gemm->SetQuant()` 仍是 TODO，可能与 int8 转置
    路径的量化配置有关，需厂商确认。
- T4-B 待做：确认/绕过 int8 转置路径（可能需要 `SetQuant` 或 128 宽
  channel 布局）、int8 的 128 宽 channel norm（K > 128）、以及量化
  epilogue（scale/bias）。

### T4-B int8：128 宽 channel norm 与 native 布局物化

- **K > 128**：int8 A/B 的 channel 是 K，超过 128 时走 128 宽 channel
  norm（`bit_width=8`、`calign_base=128`、CX ≤ 8）；K = 256/512/1024 与
  N=128,K=256 均已设备验证（逐元素精确）。
- **转置/行主序 B**：引擎的 int8 转置路径不可用（K67，Triton 复现同样
  错误），因此 `xta-to-tx81` 不再依赖引擎转置，而是用一条
  `tx81.gatherscatter`（`bytes=1`、3D strides）把
  - 转置的 A（存储 `[K, M]`），或
  - 行主序的 B（存储 `[K, N]`）

  直接物化为 native blocked 布局 `(K/128, W, 128)`，然后 GEMM 使用
  `en_trans_a = en_trans_b = 0`。
- scratch：A `M*K`、B `N*K` 字节（int8），256B 对齐，分别记录在
  `gemm_a_transpose_scratch` / `gemm_b_transpose_scratch`；物化过的
  操作数不再走 channel norm。
- 代价：转置按 1 字节块复制，性能较差（正确性优先）；等厂商修复
  int8 转置（`SetQuant` 相关）后再换成引擎路径。
- 硬件 `__Transpose`（DataMove）不可用于矩阵转置：源码
  （`tx81-intrisic/instr_adapter.c: __datamove_transpose`）按
  `get_aligned_ck(c, fmt)` 计算步长（最小档 4），只交换 H/W 并保留 channel
  向量；c=1 会被视为 4，实测得到 4 元素分组、f32 为 NaN。因此保留
  gather-scatter（K68）。
- **性能优化项（已调查，未采用）**：`RcsDataMove::Nchw2nhwc`
  （`T_T_nchw2nhwc`）曾被评估用于替代 1 字节块的 gather-scatter 物化。
  T4-E 调查结论：该指令的源必须是按 `c_width`（128/64）分块并按 tier
  padding 的布局，只有 `W ∈ {4,8,16,32,64}`（int8 另含 128）时 row-major
  源才可用；且 CRT 的 `shape2size` 未计入 padding，集成进 GEMM 管线后
  触发 `NPU LSU TDMA Timeout`。因此编译器继续使用 gather-scatter，
  `tx81.nchw2nhwc` 仅保留为实验/复现路径。详见
  [tsm_mlir_tx81_dma.md](tsm_mlir_tx81_dma.md)。
  另外 `RcsDataMove::TensorNom`（`T_T_channelnorm`）是硬件 channel-norm，
  可用于替换 CRT 里基于 gather-scatter 的 `__ChannelNorm`/`__DechannelNorm`，
  仍需单独的 wrapper、op/lowering 和设备验证。
- 设备结果（device 24，int32 精确参考）：行主序 B 的 16x16x16、
  16x16x256、16x128x256；transposed A 的 16x16x16、16x16x256；两者同时
  的 16x16x256；以及 native 的 K=256/512/1024 全部通过。
- **量化 epilogue（tile 级，T4-B）**：int32 累加器可直接在 `T.Parallel`
  中反量化，例如
  `out_f32[i,j] = acc_int32[i,j] * scale[j] + bias[j]`。
  - emitter 接受 elementwise 表达式里的 int→f32 `Cast`；
    `xta-spm-allocate` 为整数输入预留 f32 shadow，lowering 先发
    `tx81.int32_fp32`/`tx81.int8_fp32` 转换，再执行 f32 向量运算。
  - **重新量化到 int8**：`out_i8[i,j] = T.cast(T.max(acc*scale+bias, 0), "int8")`。
    emitter 把根节点的 int8 cast 当作一次转换 store（内部用 f32 计算），
    lowering 在 f32 运算后用 `tx81.fp32_int8` 写回（RND_ZERO 截断，
    越界由硬件饱和）。
  - **重新量化到 f16/bf16**：
    `out_f16[i,j] = T.cast(T.max(acc*scale+bias, 0), "float16")`（bf16 同理）。
    emitter 同样把根节点的 f16/bf16 cast 当作转换 store，表达式内部按 f32
    计算；`xta-spm-allocate` 为输出预留 f32 shadow（`f32_scratch` 的最后一
    项），lowering 在 f32 向量运算后用 `tx81.fp32_fp16`/`tx81.fp32_bf16`
    （RND_NEAREST_EVEN，与 TIR/Torch 的 cast 一致）写回窄类型输出。f16/bf16
    与 f32 混合的输入会被拒绝（CT 向量运算只能使用单一格式）。
  - 精度：int32→f32 在数值超过 2^24 时丢低位（K10）；int8 GEMM 的典型
    累加范围远小于该值。窄化转换使用 RND_NEAREST_EVEN，与 PyTorch 的
    `.to(torch.float16/bfloat16)` 逐元素一致。
  - 不使用 `__Gemm` 的融合 `enBias`/`enNegScale`/`enPosScale`/`reluMode`
    参数（K59）。
  - 设备结果（device 24，随机 per-column scale/bias，CPU f32 参考）：
    16x16x16、16x128x128、64x64x64 全部通过；重新量化到 int8 的同一组
    形状（截断参考）也逐元素相等；重新量化到 f16/bf16 的 16x16x16、
    64x64x64 和 16x128x128（N > 64 经过 C dechannel）与 Torch 的 RNE
    转换逐元素相等。

### T4-A2 f32（TF32）输入

- 支持 f32 输入 + f32 累加：`__Gemm` 的 `srcFmt = TF32(6)`（数据按
  32bit 存储，tensor core 内按有效 19bit 计算），`dstFmt = FP32(5)`。
- 精度：TF32 尾数只有 10bit。小整数输入精确；一般浮点输入有约 1e-2
  量级的误差（K=16 随机输入实测 max abs ≈ 1.5e-2），测试需用 TF32
  容差（例如 `rtol=atol=2e-2`），不能按 IEEE FP32 比较。
- 布局：f32 是 32-bit 格式，channel 对齐基数为 64，规则与 f16/bf16
  完全相同；四种转置组合都支持；channel > 64 时走 32-bit 的
  `__ChannelNorm`（`bit_width=32`），N > 64 时复用 C dechannel。
- 设备结果（device 24，小整数输入，逐元素精确）：16x16x16、64x64x64、
  16x16x128（f32 A norm）、16x128x128（B norm + C dechannel），以及
  32x16x64 的三种转置组合全部相等；随机浮点 16³ 在 2e-2 容差内。
- 与 int8 不同：f32 没有 native-layout 限制（K67 仅适用于 int8）。

### SPM 容量与 16 tile 峰值检查

- TX81 有 16 个 tile，每个 tile 是独立计算单元，各自拥有 3 MiB SPM。同一份
  kernel 代码在每个 tile 上运行，因此容量按 tile 计算，不能把 16 个 tile
  相加。`xta-spm-allocate` 在每个 `func.func` 内重置 offset，只对单函数
  （即单 tile）做顺序 bump 分配与容量检查。
- 可用容量常量（`XtaSpmAllocate.cpp`）：
  `kSpmCapacityBytes = 3 * 1024 * 1024 - 3 * 0x10000 = 2,949,120` 字节
  （2.8125 MiB）。保留项为起始 `0x10000` 窗口、顶部 `0x10000` 窗口和
  64 KiB 的 T1 global-fill scratch（`kFillScratchAddress`）。
- 所有预留路径都走同一个容量检查：`xta.alloc` 的 shared 缓冲区、
  elementwise 的 f32 shadow、reduce scratch、cumsum 的
  exclusive/total/scratch、atomic scratch，以及 GEMM 的 A/B/C channel-norm
  scratch。分配器是顺序 bump（无生命周期复用，见 K25），所以运行中的
  offset 就是该 tile 的峰值占用；超限时编译失败，不会带病启动。
- 错误信息包含请求字节数与容量；GEMM scratch 还包含 M/N/K，例如：
  `SPM allocation exceeds the per-core capacity: gemm A scratch (M=256,
  K=256): 3055360 bytes requested, capacity 2949120`。
- 参照实现对比：`triton_tx81_v3.6/third_party/tsingmicro/backend/core_ir.py`
  定义 `SPM_CAPACITY_BYTES = 3 MiB - 2 * 0x10000 = 3,014,656`，由
  `python/triton/compiler/compiler.py` 在 load/launch 前用
  `metadata.shared > max_shared` 抛 `OutOfResources`；`metadata.shared` 来自
  `AllocateSharedMemoryPass` 写入的 `triton_tsm.spm_use`
  （liveness-aware，取同时活跃缓冲区的峰值）。本后端沿用同样的“按 tile
  峰值、编译期失败”语义，但多保留 64 KiB 给 fill scratch，因此容量比参照
  实现小 64 KiB；同时分配器不做生命周期复用，峰值即顺序 offset。

#### 3 × 64 KiB 保留区

每 tile 的 3 MiB SPM 地址空间划分如下（`0x300000 = 3 MiB`）：

| 地址范围 | 大小 | 用途 |
| --- | --- | --- |
| `[0x000000, 0x010000)` | 64 KiB | 起始保留窗口；分配器从 `kSpmBase = 0x10000` 开始，生成的 kernel 不使用这段地址。参照 Triton 实现同样扣除该窗口。 |
| `[0x010000, 0x2E0000)` | 2.8125 MiB | 可分配区（`kSpmAllocatableBytes`），所有 shared buffer 与 lowering scratch 都从这里 bump 分配。 |
| `[0x2E0000, 0x2F0000)` | 64 KiB | **T1 global-fill scratch**：`__Memset` 只能写 SPM，因此对 DDR/global buffer 的 `T.fill` 先 memset 到该窗口，再 `__Barrier` + `__WDMA1d` 搬回 DDR。地址固定为 `kFillScratchAddress`。 |
| `[0x2F0000, 0x300000)` | 64 KiB | 顶部保留窗口；分配器不允许越过 `kSpmCapacityBytes`，避免触碰 SPM 顶端。参照 Triton 也保留顶部窗口。 |

- fill scratch 永久保留、不复用：当前 bump 分配器没有生命周期分析（K25），
  预留固定窗口可以保证 global fill 不会与普通 buffer 冲突；单次 fill 超过
  64 KiB 会被拒绝（K24）。
- 容量公式：`3 MiB - 起始 64 KiB - 顶部 64 KiB - fill 64 KiB = 2,949,120` 字节。
- 参照 Triton 的 `SPM_CAPACITY_BYTES = 3 MiB - 2 * 0x10000 = 3,014,656`
  只扣除起始与顶部两个窗口；本后端多扣 fill scratch，故少 64 KiB。

## 5. 风险与未知

- `xta.gemm`/`tx81.gemm`/`__Gemm` lowering 已新增并设备验证（T4.1a）；
  四种转置组合也已设备验证（T4.2）；累加路径已设备验证（T4.3a）。
- `__Gemm` 的 batch 与 srcFmt/dstFmt 形参是 `int64_t`，lowering 按 i64 传递；
  `bool` 形参按 i8 传递。设备运行正常。
- 转置时前端只暴露存储布局（A `[K,M]`、B `[N,K]`），不会交换逻辑维；
  emitter/verifier 按存储布局校验，lowering 只翻转 `enTransB`。
- 隐式 blocked 布局已在设备确认：channel = 16/32/64 时 `(1,M,N)` 与
  row-major 一致，无需 ChannelNorm；转置后 channel 轴移动，结论不变。
- `C` 是 `local.fragment`，本后端映射为 SPM，但无 layout inference，不能依赖 CUDA
  fragment 布局。
- `psum` 使用 dstFmt；`clear_accum=False` 在未初始化 C 上会读到垃圾值，
  因此累加前必须先用 `clear_accum=True` 写一次 C，或先把有效初值 copy
  进 fragment。verifier 与 emitter 不再拒绝累加。
- K > 64 已由 T4.1b 支持；N > 64 已由 T4.1c 支持。T4.4b 取消了“必须
  非转置”的限制：A、B、C 各自按自己的 channel extent 决定是否 norm，
  转置可与任意 K/N 组合（A 转置时 channel 为 M，B 转置时为 K，C 恒为
  N）。T4.4c 支持非对齐 extent：余数块按对齐档位 padding
  （`c0_align != 0`）。T4-E 把 M/N/K 与 channel extent 的上限统一扩到
  NE 指令上限 16384，并支持 int8 的余数 K 块（物化时整块 + 余数块两次
  gather-scatter）。容量按 tile 峰值检查，放不下的组合在编译期失败。
- M 无需额外布局处理（非 channel 轴时）；上限 16384，实际受 SPM 容量
  约束：多个大 GEMM 或额外缓冲区叠加时，`xta-spm-allocate` 会报明确错误。
- int8 的引擎转置路径不可用：`trans_src_b = true`（B 行主序 `[K, N]`）
  与 `trans_src_a = true` 在设备上算错。Triton 用完全相同的 `tx.gemm`
  （`src_fmt=0`、`dst_fmt=4`、`trans_src_b=true`）复现了同样的错误，
  而 f16 行主序 B 在两个编译器上都正确，因此这是**引擎/CRT 的 int8
  转置路径限制**，不是 TileLang lowering 的问题。CRT `gemm.c` 的
  `gemm->SetQuant()` 仍是 TODO，可能是相关配置；需要厂商确认。
  T4-B 已绕过该路径：转置 A / 行主序 B 由 `xta-to-tx81` 用
  gather-scatter 物化为 native 布局（1 字节块，性能较差），
  GEMM 始终使用 `en_trans_a = en_trans_b = 0`。详见 T4-B 小节与 K67。
- int8 的 128 宽 channel norm（K > 128）与量化 epilogue（scale/bias）
  属于 T4-B；T4-E 已支持 int8 的余数 K 块（norm 与 gather-scatter 物化
  两条路径）以及 16/32-bit 格式的余数通道。

## 6. 探针（本地、git 忽略）

`dev_dbg/gemm/`：

- `probe_gemm_frontend.py` — plain/transA/transB/clear/policy 的槽位 dump；
- `probe_gemm_shapes.py` — 非方阵 M=32,N=48,K=64 的槽位顺序与非法 shape；
- `probe_gemm_emit.py` — 推荐的 64³ 配置及其 emitter/lowering 输出。
