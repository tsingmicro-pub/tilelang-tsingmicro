# TX81 分块 GEMM：布局原生 staging 与常驻 blocked 累加器

设计文档。目标是把分块 GEMM 的 K 循环里由**编译器自己引入**的布局变换
（`channel_norm A/B`、`dechannel C`）消除，从而一并去掉它们迫使的
gap barrier。背景与实验数据见
[`tsm_mlir_tx81_pipeline.md`](tsm_mlir_tx81_pipeline.md) §5、§5bis。

Last updated: 2026-11-13.

## 1. 动机

分块 GEMM 的每个 K 步当前生成：

```text
rdma4d A → rdma4d B → channel_norm A → channel_norm B
        → [gap-sync] gemm → [producer-sync] dechannel C → [gap-sync]
```

其中三次布局变换**不是算法需要的**，而是"staging 按 row-major 搬入、
引擎要 blocked 布局"这一实现选择的结果：

| op | 来源 | 代价 |
| --- | --- | --- |
| `channel_norm A` | A tile 以 `[bm, bk]` row-major 搬入，引擎要 `(bk/64, bm, 64)` | 一次整块布局变换 + 一条 gap barrier |
| `channel_norm B` | 同上，channel 轴是 N | 同上 |
| `dechannel C` | 每个 `xta.gemm` 都把累加器当独立 op，进出各变换一次 | 一次整块反变换 + 一条 producer barrier + 一条 gap barrier |

实验（`tsm_mlir_tx81_pipeline.md` §5bis）：去掉这三类 op 迫使的 barrier 可以
拿到 **30.7%**（2048³），但直接删 barrier 不可接受——`channelnorm.c` 内部的
gather-scatter 是异步的，删掉就是竞态。**正确的做法是消除 gap op 本身**：
K 循环里没有 gather-scatter，就没有 gap 规则可触发，barrier 自然归零，且
不依赖 16 条 DMA 历史窗口的侥幸（K64）。

## 2. 现状与代码位置

- 布局规则：`include/tx81/Conversion/XtaToTx81/GemmChannelLayout.h`
  - `channelAlignBase(elemBytes)`：f16/bf16/f32 为 64，int8 为 128。
  - `needsChannelNorm(extent, base)`：extent 超过一个 base 块，或不是对齐 tier。
  - `alignedChannelExtent` / `channelRemainderAlign`：整块 + 补齐的余数块。
- 变换决策与发射：`XtaToTx81.cpp` `lowerGemm`（`:1200` 附近的
  `normalizeA/B/C`，`:1300` 的 C priming，`:1340` 的 dechannel）。
- staging 拷贝：`xta.copy_region` → 一条 4-D 描述符（`XtaToTx81.cpp`
  `lowerCopyTile`）；全连续时退化为 1-D DMA。
- SPM scratch 尺寸：`XtaSpmAllocate.cpp` 为 `gemm_a/b/c_scratch` 预留
  `W*aligned(C)` 个元素，256 B 对齐。

## 3. 方案

分两步，可以独立落地、独立验证。

### 3.1 第一步：staging 直接产出 blocked 布局（推荐先做）

**核心观察**：4-D 描述符已经支持"源 strided、目的 packed"。把 A tile 的
`bk/base` 个列条带分别搬到目标块即可，无需先搬 row-major 再变换。

对 A tile `A[by*bm .. +bm, kk*bk .. +bk]`（A 为 `[M, K]` row-major）：

```text
for j in 0 .. ceil(bk/base)-1:
    count      = min(base, bk - j*base)
    源地址     = A + (by*bm*K + kk*bk + j*base) * elemBytes
    源 strides = [K]            # 行间距，元素
    iterations = [bm]
    目的地址   = a_blocked + j*bm*aligned_base*elemBytes
```

- 目的块按 `(j, row, lane)` 排列，正是引擎的 blocked 布局
  `(C/base, W, base)`；每个块内部连续。
- 余数块：`count < base` 时先 `memset` 该块为 0 再拷 `count` 列（保持
  引擎对补齐块的期望，与当前 `__ChannelNorm` 的 `c0_align` 语义一致）。
- B 同理（channel 轴是 N，条带按 N 切）。
- 描述符数量从 1 变成 `bk/base`（f16、bk=512 时是 8 条）。这些描述符是
  异步下发、互相独立，命令开销远小于一次整块布局变换。

**实现要点**

1. `xta.alloc` 增加布局属性（如 `layout = "channel_blocked"` + `base`），
   由 emitter 给"作为 GEMM A/B 操作数的 staging buffer"打标。
2. `lowerCopyTile` 检测目的 buffer 的 blocked 布局，按上面的形式发射多条
   `rdma4d`/`wdma4d`（复用现有 4-D 描述符，不需要新 CRT 入口）。
3. `lowerGemm` 对带 blocked 布局的操作数**跳过** `channel_norm`。
4. `XtaSpmAllocate` 的 scratch 尺寸公式不变（`W*aligned(C)`），因为目的
   大小一致；只是不再需要保留 norm 的中间结果。
5. barrier pass 无需改动：没有 `channel_norm`，就没有 gap op。

**限制**

- 只对"staging buffer 以 GEMM 操作数身份存在"的情况生效；如果同一 buffer
  还被其它 op 以 row-major 方式使用，conservative 地保留原路径。
- `xta-to-cpu` 需要拒绝 blocked 布局（同它现在拒绝非 row_major 的做法）。

### 3.2 第二步：累加器跨 K 循环常驻 blocked

**现状**：每个 `xta.gemm` 都是一个独立的整块 GEMM，累加器 `C` 在
row-major 与 blocked 之间来回变换；`accumulate=true` 时还要先把上一次的
C 通过 `channel_norm` 预置进 scratch。

**目标**：

- `xta.gemm` 增加"psum 已是 blocked 布局"的语义（例如 C buffer 也带
  `channel_blocked` 布局，或新增 `psum_blocked` 属性）。
- 循环内所有 GEMM 共用同一份 blocked scratch，不做 norm、不做 dechannel。
- K 循环结束后（结果写回前）做**一次** `dechannel`。

**实现要点**

1. emitter 把累加器 fragment 标为 blocked，并在最后一次 store 前插入一次
   反变换。
2. `lowerGemm`：操作数/累加器带 blocked 布局时，跳过 C priming 与
   dechannel，直接把 `dst = psum = c_blocked` 交给引擎。
3. `XtaSpmAllocate` 只预留一份 `M*aligned(N)`，不再是"每个 GEMM 一组"。

**收益**：每步少一次 `dechannel`（真实计算量）与两条 barrier
（producer + gap）；K 循环内 gap op 归零。

### 3.3 机制细节：一条 tile 拷贝如何变成 N 条块拷贝

以 f16（`base = 64`）、A tile `[bm, bk] = [128, 256]`、A 矩阵 `[M, K]`
row-major 为例。引擎要的 blocked 布局是 `(K/64, M, 64)`，即 4 个块，
第 j 块存放 A 的第 `[64j, 64j+64)` 列：

```text
源（A tile，row-major）            目的（blocked，4 块连续）
   列 0..255                         块0        块1        块2        块3
 ┌──────────────────┐            ┌─────────┬─────────┬─────────┬─────────┐
r│  ................│   ─────►   │ col0-63 │ col64-  │ col128- │ col192- │
o│  ................│            │  x128行 │ 127x128 │ 191x128 │ 255x128 │
w│  ... 128 行 ...   │            └─────────┴─────────┴─────────┴─────────┘
 └──────────────────┘             每块 = [bm, 64] 连续
```

每块对应一条 4-D 描述符（复用现有 `tx81.rdma4d`）：

| 描述符 j | `elem_count` | `stride0` | `iteration0` | 目的偏移 |
| --- | --- | --- | --- | --- |
| 0 | 64 | `K`（行间距） | 128 | `a_blocked + 0` |
| 1 | 64 | `K` | 128 | `a_blocked + 128*64*2 B` |
| 2 | 64 | `K` | 128 | `a_blocked + 2*128*64*2 B` |
| 3 | 64 | `K` | 128 | `a_blocked + 3*128*64*2 B` |

源地址依次为 `A + (by*bm*K + kk*bk + 64j) * 2 B`。4 条描述符互相独立、
异步下发，和当前"1 条描述符 + 一次 gather-scatter"相比：**少一次整块布局
变换，多 3 条 DMA 命令**。

B 同理：B 存储 `[K, N]`、channel 轴是 `N`，块数 `ceil(N/64)`，每条描述符
`elem_count = 64`、`iteration0 = bk`、`stride0 = N`。

余数块（`C % 64 != 0`，例如 `K = 1500` → `ceil = 24` 块，最后一块只有
28 列）：先 `memset` 该块为 0，再发一条 `elem_count = 28` 的描述符覆盖
前 28 列，剩余 36 列保持 0 —— 与 `__ChannelNorm` 的 `c0_align` 补齐语义一致。

### 3.4 改动清单

| 文件 / 位置 | 改动 | 规模 |
| --- | --- | --- |
| `src/tsingmicro/dialect/XtaOps.td` + `XtaDialect.cpp` | `layout` 增加 `channel_blocked`，verifier 允许它出现在 shared `xta.alloc` 上 | 小 |
| `tilelang/tsingmicro/emit/emitter.py` | 给"作为 GEMM A/B 操作数的 staging buffer"打 blocked 标记；给累加器 fragment 打标记并在最后一次 store 前插一次 dechannel | 中 |
| `XtaToTx81.cpp` `lowerCopyTile` | 目的为 blocked 时按块发射多条描述符（余数块先 memset） | 中 |
| `XtaToTx81.cpp` `lowerGemm` | 操作数/psum 为 blocked 时跳过 `normalizeA/B/C` 与 dechannel | 中 |
| `XtaSpmAllocate.cpp` | blocked buffer 按 `ceil(C/base)*W*base` 计容（与现有 `alignedChannelExtent` 一致），仍 256 B 对齐 | 小 |
| `XtaToCpu.cpp` | 显式拒绝 blocked 布局 | 小 |
| `InsertBarrier.cpp` | 无需改动（没有 gap op 就没有 R2 规则触发） | — |

## 4. 预期结果

| 指标 | 现在 | 第一步后 | 两步后 |
| --- | --- | --- | --- |
| K 步内布局变换 | 3 | 1（C dechannel） | 0 |
| K 步内 barrier | 3 | 2 | **0** |
| K 步内 gather-scatter | 2–4 | 0 | 0 |
| 依赖 16 条窗口 | 是（现状必须插 barrier） | 否 | 否 |
| 预期收益（2048³） | — | 约 10–15% | 约 25–30% |

收益区间来自 §5bis 的分项实测：`skip-gap-before-dma`（迭代间那条）
单独 11%，三类合计 30.7%。第二步把前两类 gap 的**来源**消除，因此不需要
任何"跳过同步"的赌注。

## 4bis. 第一步（A-staging）实测：正确但更慢，默认关闭

按 §3.1 实现了"staging 直接写 blocked 布局"，并在设备 24 上做了 A/B。
**结论：正确性成立，但性能明显回退，因此默认关闭**（`TSM_BLOCKED_STAGING=1`
保留实现，供后续改进）。

正确性（全部通过）：f16/bf16/f32；`K = 384`（非 128 倍数、`bk=128`）；
512³、1024³、2048³、4096³；tile `(256,512,512)`、`(128,128,64)` 等。
结构上 A 的 channel norm 确实消失（`bk=512` 时 norm 8→4），描述符按
`bk/64 = 8` 条发出，每条 `elem_count=64, stride0=K, iteration0=rows`。

性能 A/B（f16，`--bench` 取均值）：

| shape / tile | row-major staging + norm | blocked staging | 变化 |
| --- | --- | --- | --- |
| 2048³ / (256,512,512) | 1.1550 ms | 1.9282 ms | **-67%** |
| 2048³ / (256,512,128) | 1.5666 ms | 2.1213 ms | **-35%** |
| 4096³ / (256,512,512) | 7.7001 ms | 13.5248 ms | **-76%** |

原因：一次整块 DMA 被拆成 8 条只搬 `64 x rows` 个元素的描述符。每条
描述符的行跨度是 `K` 个元素（4 KB），但只取 128 B，DMA 的行效率极低；
一次整块拷贝则可以在内部以 512 列（1 KB）为粒度流式搬运。**布局变换的
代价低于 DMA 效率的损失。**

### 调研结论：DDR→SPM 的"目的侧 strided"在引擎层不存在

前面记录的三条改进方向都指向同一个问题：能否用**一条**命令把 DDR 里的
row-major tile 直接写进 SPM 的 blocked 布局（目的侧带 stride）？查
`tx81-intrisic` 源码，结论是**不能**。

| 引擎 | API | stride 作用在哪一侧 | 另一侧 |
| --- | --- | --- | --- |
| RDMA（DDR→SPM） | `__Rdma4d(dest, src, count, stride0..2, iteration0..2, fmt)` | **只有 src（DDR）** | 目的 SPM **packed** |
| WDMA（SPM→DDR） | `__Wdma4d(...)` | **只有 dst（DDR）** | 源 SPM **packed** |
| TDMA gather/scatter（SPM→SPM） | `dm->GatherScatter(instr, src, dst, size, src_si, dst_si)` | **两侧都带** 3 组 stride/iteration | — |
| TDMA layout 变换 | `Nchw2nhwc` / `TensorNom` | 形状驱动，不是 stride | — |

证据：

- `instr_adapter.c` 的 `__set_rdma_config`：
  `dst_end = dst + iteration0*iteration1*iteration2*elem_count*bytes - 1`
  —— 目的端完全 packed，stride 只参与 `src_end` 的计算；`__set_wdma_config`
  对称（`src_end` packed）。
- 唯一两侧都带 stride 的是 `__datamove_gatherscatter`
  （`I_TDMA`，opcode `..._T_T_gatherscatter`），但 CRT `__GatherScatter`
  对 **src 和 dst 都** 校验 `[0, 3 MiB - 64 KiB)` 的 SPM 范围
  （`tx81_run.c` / `tx81_run.h` 的 `TX81_GS_SPM_ADDR_*`），即
  **只支持 SPM→SPM**，读不了 DDR。
- 另外 `__datamove_gatherscatter` 里有 `ASSERT(dst_strideN >= size)`
  —— 目的端不允许重叠写。

因此 §4bis 里那三条"改进方向"的实际可行性是：

| 方向 | 可行性 |
| --- | --- |
| 给描述符加目的侧 stride | **不可行**，硬件没有这个字段 |
| 用 gather-scatter 从 DDR 直接铺 blocked | **不可行**，该引擎只接受 SPM 地址 |
| 用硬件 layout 变换（`Nchw2nhwc` / `TensorNom`） | 需厂商修复 K69 的可靠性问题（组合使用会触发 TDMA 超时；`TensorNom` 的对照实验曾直接把卡打挂） |

**结论：只要 `block_K > 64`，"DDR→SPM 一次写成 blocked"就无法实现。**
blocked 布局只能由一次额外的 SPM 内变换产生（现有 `__ChannelNorm` / 硬件
layout 变换），也就是当前路径。这与 §4bis 的实测（多描述符拆分 -67% ~
-76%）互相印证：我们用一个效率更低的替代实现了那次变换。

因此本方向的收益只能来自**减少变换的次数**，而不是消除变换本身：

- **第二步（累加器常驻 blocked）仍然成立**：累加器本来就是引擎写出的
  blocked 结果，只要跨 K 循环保持它、结束时只反变换一次，就省掉每步的
  一次 `dechannel` 和两条 barrier，且不需要任何新的硬件能力。
- 第一步（staging 直写 blocked）**放弃**，除非厂商提供可用的硬件 layout
  变换（`TensorNom`）或给 DMA 增加目的侧 stride。

### 遗留的改进方向

1. **用 `__ChannelNorm` 的硬件路径**（`TensorNom`，见 `tsm_mlir_tx81_dma.md`
   §3），它可能比 gather-scatter 版更快，但仍是一次额外变换；前提是厂商
   修掉 K69 的组合使用超时问题。
2. 若将来要重启第一步（staging 直写 blocked），只在 `bk` 较小（如 64/128）
   时才有意义：块数少，多描述符拆分的损失小（实测 `bk=128` -35%，
   `bk=512` -67%），但仍然是负收益，因此维持关闭。

## 4ter. 第二步（累加器常驻 blocked）实现与实测：有效

按 §3.2 实现，**默认开启**，`TSM_BLOCKED_ACCUM=0` 可退回每步 prime +
dechannel 的旧行为（排查问题、做 A/B 时用）。

### 4ter.1 改了什么

| # | 位置 | 内容 |
| --- | --- | --- |
| 1 | `XtaOps.td` / `TileBuilder` | `xta.gemm` 新增可选 `c_prime` / `c_drain`（缺省 true，等价原行为） |
| 2 | `emitter.py` | 展开的循环里、`accumulate`、循环体**恰好一个** GEMM 且不 clear 其输出时：`c_prime = (index==0)`、`c_drain = (index==last)`；`TSM_BLOCKED_ACCUM=0` 关闭 |
| 3 | `XtaToTx81.cpp` | `if (accumulate && cPrime)` 才 prime；`if (normalizeC && cDrain)` 才 dechannel |
| 4 | `XtaSpmAllocate.cpp` | 链式累加器的 C scratch 从 **SPM 顶部**专用预留，per-op arena 上限压到它下面，避免被其他 op 的 scratch 覆盖 |
| 5 | `kernel_cache.py` | cache key 记录 `TSM_BLOCKED_ACCUM` |

安全性守卫（`_loop_chain_candidate`）：循环体内多于一个 GEMM、或循环内 clear 该
GEMM 自己的输出时，**不启用链**，退回每步 prime + dechannel。

### 4ter.2 实测（设备 24/25，f16）

IR（2048³，tile `(256,512,512)`，bk=512，4 步）：

| | 改前 | 改后 |
| --- | --- | --- |
| `channel_norm` | 12 | **9**（4 A + 4 B + 1 C prime） |
| `dechannel` | 4 | **1** |
| `barrier` | 12 | **6** |

性能（`--bench` 均值）：

| shape / tile | 改前 | 改后 | 提升 |
| --- | --- | --- | --- |
| 2048³ / (256,512,512) | 1.1515 ms | 1.0005 ms | **+15.1%** |
| 4096³ / (256,512,512) | 7.6960 ms | 6.9500 ms | **+10.7%** |

正确性：f16/bf16、`K=384`（非 128 倍数）、512³–4096³、tile `(128,128,64)` 与
`(256,512,512)` 全部 PASS（多次重复）。f32 在 2048³ 的大 tile 上被 SPM 容量
拒绝——这是既有的容量上限（基线里 f32 用更小的 tile），报错信息清晰，非本次
改动引入。

回归：`testing/python/tsingmicro` 完整套件在链式累加器开启下 **581 passed**
（32 分 27 秒，设备 24，`TSM_ASYNC_GATHER_SCATTER=1`）；默认值切换到开启后，
清冷缓存重跑 `test_tsingmicro_gemm.py` **203 passed**（6 分 0 秒，含
accumulate、epilogue、int8、f32、tiled、whole-extent）。新增
`test_emit_k_loop_accumulator_chain`、
`test_lower_k_loop_accumulator_dechannels_once`、
`test_lower_k_loop_accumulator_opt_out`（`TSM_BLOCKED_ACCUM=0` 退回 4 次
dechannel）、
`test_k_loop_accumulator_device`（f16/bf16）。全套件通过后把默认值改为**开启**。

## 5. 验证

正确性（设备）：

- 形状：`K` 为 base 整数倍与非整数倍（如 1500）、`N` 非 tier（如 70/100）、
  M 非 2 的幂（如 1000）；dtype f16/bf16/f32；tile 组合覆盖
  `bk ∈ {64,128,256,512}`。
- 现有 `test_tsingmicro_gemm.py` 全量回归（含 `test_tiled_gemm_device` 与
  `test_whole_extent_tile_device`）。
- 余数块的零填充必须逐元素验证（否则引擎会读到上一轮的残留）。

结构：

- 断言 K 循环内 `tx81.channel_norm` / `tx81.dechannel_norm` 计数为 0
  （第二步后），以及 `tx81.barrier` 计数为 0。
- 断言描述符数量为 `ceil(bk/base)`，且第二块的目的偏移是
  `bm*base*elemBytes`。

性能：用 `dev_dbg/gemm/probe_tiled_gemm.py` 在 512³/1024³/2048³/4096³ 上
做 A/B，与 `tsm_mlir_tx81_gemm_perf.md` 的基线对比。

## 6. 风险

| 风险 | 处理 |
| --- | --- |
| 余数块未清零导致脏读 | 先 memset 整块再拷；设备上用"连续两次不同输入"的探针验证 |
| 描述符数量上升（`bk/64` 条） | 都是异步小命令，实测收益为准；`bk=512` 时 8 条 |
| 引擎对 blocked 布局的期望与推导不一致 | 先只改 A（单操作数），用现有 `channel_norm` 路径做对照；一致后再改 B |
| 与 `xta-to-cpu` 的契约 | 该布局在 CPU 后端显式拒绝 |
| 端序/块内 lane 顺序 | 直接复用 `__ChannelNorm` 的布局定义（`(C/base, W, base)`），不自定义 |

## 7. 分阶段实施

1. **A-staging**：只改 A 操作数（`bk` 轴），其余不变；验证正确性与
   barrier 计数（3 → 2），确认布局推导无误。
2. **B-staging**：同样处理 B（`N` 轴）。此后 K 步内只剩 C 的 dechannel，
   barrier 3 → 1…2。
3. **Blocked 累加器**：第二步改造，barrier 归零。
4. 每阶段独立提交，各自的设备回归与性能数据附在提交信息里。

## 8. 代码锚点

- 布局规则：`tilelang/tsingmicro/include/tx81/Conversion/XtaToTx81/GemmChannelLayout.h`
- GEMM lowering：`tilelang/tsingmicro/lib/Conversion/XtaToTx81/XtaToTx81.cpp`
  （`lowerGemm` 的 `normalizeA/B/C`、C priming、dechannel）
- staging 拷贝：同文件 `lowerCopyTile`
- scratch 尺寸：`tilelang/tsingmicro/lib/Conversion/XtaToTx81/XtaSpmAllocate.cpp`
- 发射器：`tilelang/tsingmicro/emit/emitter.py`（`_emit_gemm`、`_emit_copy`）
- 探针：`dev_dbg/gemm/probe_tiled_gemm.py`
- 相关文档：`tsm_mlir_tx81_pipeline.md`（§5bis 实验）、
  `tsm_mlir_tx81_gemm_perf.md`（基线）、`tsm_mlir_tx81_dma.md` §7
  （4-D 描述符契约）
