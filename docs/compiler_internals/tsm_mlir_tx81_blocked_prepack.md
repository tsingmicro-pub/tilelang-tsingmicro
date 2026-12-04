# TX81 blocked 权重预打包（设计）

把 GEMM 的 B（权重）在 kernel 之外预打包成 engine 的 blocked 布局，kernel 里只剩
一次 1-D 连续 DMA。目标是省掉 B 的 512 KiB 重复（staging 与 norm scratch 合一），
并解锁更大的 tile。本文只做设计，不包含实现。

Last updated: 2026-11-16.

## 1. 背景

参考形状（2048³、tile 256×512×512、f16）的 GEMM 区间活跃集是：

```text
A staging 256 KiB + B staging 512 KiB + a_scratch 256 KiB
+ b_scratch 512 KiB + C 512 KiB = 2 MiB
```

`a_scratch`/`b_scratch` 是 `channel_norm` 的输出。engine 只认 blocked 布局
`(channel/64, rows, 64)`，而 DDR 里的 B 是 row-major，所以今天必须在 SPM 里再
放一份转换结果。

两条“让 DMA 直接写 blocked”的路径已经实测否决：

- **blocked staging（rdma4d）**：描述符的 stride 只作用于源侧，目的端必须紧凑，
  最内层 run 恒为 64 个 f16（128 B），2048³ 1.0069 → 1.8972 ms。
- **gather-scatter 直写**：源/目的 stride 独立，但源侧仍是 128 B run，
  7.2882 ms 且结果 NaN。

唯一还成立的路径是：**让 DDR 里就存 blocked 布局**。此时一个 block 的
`rows × 64` 个元素在 DDR 与 SPM 里都连续。K 循环的一步只覆盖部分 K，所以
拷贝是 `blocks` 段连续 run（每段 `rows × 64` 个元素，参考形状下 64 KiB），
而不是一条 1-D DMA；run 长度远高于 1 KB 的带宽拐点。只有当 tile 覆盖全部 K
时才会退化成一条 1-D DMA。

## 2. 收益

### 2.1 SPM

| 配置 | B 处理 | GEMM 区间 | 是否可行（≤ 2949120 B） |
| --- | --- | --- | --- |
| (256,512,512) 今天 | staging + norm | 2 MiB | 是（剩 832 KiB） |
| (256,512,512) B 预打包 | 单份 blocked staging | 1.5 MiB | 是（剩 1344 KiB） |
| **(512,512,512) 今天** | staging + norm | **3 MiB** | **否** |
| **(512,512,512) B 预打包** | 单份 blocked staging | **2.5 MiB** | **是（剩 320 KiB）** |

`(512,512,512)` 单 tile 的有效 `bm` 从 256 提到 512，按 `bytes = 2·M·N·K·(1/bn +
1/bm)` 计算，搬运字节约为基线的 0.67 倍——与 G=2 的分组收益同量级，但不需要
分组，也不需要更多累加器。这是本设计的主要动机。

### 2.2 与已落地改动的关系

- epilogue 纯 cast 已去掉 512 KiB f32 shadow（`5e8eb36d`），否则
  `(512,512,512)` 的 epilogue 会正好顶到 2.5 MiB。
- B 预打包只去 B 的重复；A（activation）每次调用都不同，预打包不划算，
  所以 A 仍走 staging + norm。G=3（3A 768 K + B 512 K + 3C 1.5 MiB + a_scratch
  256 K = 3 MiB）仍然放不下，需要 A 也 blocked 才能到 2816 KiB。

## 3. 范围

**做**：非转置 B（channel = N）、f16/bf16/f32、`N > 64` 且 `N % 64 == 0`。
**不做（V1）**：A 的预打包；转置 B（channel = K，机制相同但先验证一条）；
int8 B 的 native-layout 物化（可复用同一机制，单独排期）。

## 4. 接口方案

三个候选：

| 方案 | 谁负责 prepack | 优点 | 缺点 |
| --- | --- | --- | --- |
| a. 图级 prepack kernel + 参数标注（推荐） | 调用方 | 改动最小，无缓存失效问题 | 调用方多一步 |
| b. adapter 自动 prepack + 缓存 | txda JIT adapter | 用户无感 | 失效策略做错会静默错数据 |
| c. host 侧 prepack | adapter/调用方 | 不占设备时间 | 大权重走 CPU 慢，且仍要一次 DMA |

V1 只做 **a**。接口草案：

```python
# 1) 一次性把 row-major 权重转成 blocked 布局（一个独立 kernel）
b_blocked = tilelang.tsingmicro.prepack_blocked(B)  # DDR workspace, 形状逻辑上仍是 [K, N]


# 2) GEMM kernel 声明该参数已 blocked
@T.prim_func
def kernel(A: T.Tensor((M, K), "float16"), B: T.Tensor((K, N), "float16", prepacked="channel_blocked"), C: T.Tensor((M, N), "float16")):
    ...
    T.gemm(a, b, c)
```

`prepack_blocked` 是页面级 helper：分配一个与 B 同尺寸的 DDR workspace，跑一个
把 `(K, N)` row-major 写成 `(N/64, K, 64)` 的 kernel（可以复用 gather-scatter，
它是一次性成本），返回 workspace。调用方负责保存它在权重生命周期内不变。

### 4bis. 选型 helper

`tilelang.tsingmicro.select_gemm_config(M, N, K)` 按实测表返回
`GemmConfig(block_m, block_n, block_k, group, prepack_b)`：

| 形状（f16，静态权重） | 推荐 | 实测 |
| --- | --- | --- |
| 2048³ / 4096³ | (512,512,512)，预打包 B | 0.787 / 5.26 ms |
| 1024³（网格只有 4 块） | (256,512,512)，预打包 B | 未测，避免网格塌陷 |
| 未分组 256-tile 的网格超过一个 wave（>16 blocks）且 M 整除 512 | (256,512,512)，G=2，不预打包 | 1536x2048x2048 0.6823 ms |
| N 不是 512 的倍数 | (256,512,512)，不预打包 | 基线 |

```python
import os

import tilelang
from tilelang.tsingmicro import build_gemm_kernel, prepack_blocked, select_gemm_config

config = select_gemm_config(M, N, K)
b = B
if config.prepack_b:
    b = prepack_blocked(B)  # 权重加载后做一次
    # 编译时把 B 的参数下标告诉后端（原型开关；pass_configs 待注册 key）
    os.environ["TSM_PREPACKED_PARAMS"] = "1"
compiled = tilelang.compile(build_gemm_kernel(M, N, K, config), target="tx81", execution_backend="txda")
compiled(A, b, C)
```

`build_gemm_kernel` 会按 `config.group` 生成 G 个 M tile 共享一份 B 的 kernel
（K87；`tsm_mlir_tx81_backlog.md` §4 C1），并对不能整分块的 shape 直接报错。
分组分支返回 `prepack_b=False`（256-tile 尺寸下预打包中性），所以上面那段
`if` 对默认选型不会触发预打包。

## 5. 编译器改动

### 5.1 参数布局标注

现状：`isBlockedLayout` 只看 `xta.alloc` 的 `layout` 属性；kernel 参数（memref
参数）在 `xta` 层没有 layout 信息，`xta-to-tx81` 把参数一律当作 row-major
global。需要：

- 前端把 `prepacked="channel_blocked"` 写进 PrimFunc 的 buffer 注解；
- emitter 把它变成 `xta` 函数参数上的属性（例如
  `xta.param_layout = {1 = "channel_blocked"}`）；
- `BufferInfo` 增加 `layout` 字段，参数和 alloc 都填。

### 5.2 allocator

`xta-spm-allocate` 的 `normalizeB` 已经按 `bBlocked` 跳过（`fc6bcd33`）。这里
只需让 `isBlockedBuffer` 同时识别参数标注，不预留 `gemm_b_scratch`。

### 5.3 lowering

`xta-to-tx81` 三处：

1. `normalizeB` 跳过（同一谓词，已存在）；
2. **拷贝降级**：源参数被标记 blocked、目的 staging 也是 blocked 时，整块搬运
   是连续的，降成一条 `Rdma1d`（不是 4D 描述符）。这是本设计唯一的新
   lowering 分支；
3. 参数的数量检查：`dst.count == K * N`，且与 `memref` 的逻辑形状一致。

### 5.4 verifier

编译期拒绝：

- `N <= 64` 或 `N % 64 != 0`（blocked 布局要求整块）；
- 标记 blocked 的参数参与非 GEMM 的直接访问（例如 elementwise 读它），因为
  逻辑形状与物理布局不一致；
- 转置 B（V1 不支持）。

### 5.5 缓存键

如果将来走 adapter 方案，布局标记必须进 JIT 缓存键（同 `TSM_*` 现有做法）。
V1 的图级方案由调用方显式产生 workspace，kernel 缓存键已经包含 IR，无需额外项。

## 6. 执行层契约

V1（图级）：

1. 调用方在权重加载后调用一次 `prepack_blocked`；
2. 把返回值作为 GEMM kernel 的 B 参数传入；
3. 权重变化时必须重新 prepack。**传错张量不会报错，只会算错**，这是本设计的
   最大风险，靠文档与测试约束。

后续（adapter 自动缓存）需要：缓存键 `(data_ptr, dtype, shape, 内容版本)`；
无法可靠判断内容版本时，只在显式标注“静态权重”时启用。

## 7. 正确性与测试

- **IR 级**：B 参数标记 blocked 的 kernel，`tx81` 里没有 B 的 `channel_norm`、
  没有 `gemm_b_scratch`，拷贝是一条 `tx81.rdma1d`；slack 报告 peak 从 2 MiB
  降到 1.5 MiB，`(512,512,512)` 的高水位 2.5 MiB。
- **负例**：`N = 100`、转置 B、未标注却按 blocked 使用——编译期报错。
- **设备**：f16/bf16/f32 各一组，与 `torch.mm` 逐元素一致；覆盖 G=1、G=2、
  `(512,512,512)` 单 tile；`TSM_ASYNC_GATHER_SCATTER` 两种模式。
- **prepack 正确性**：单独测试 `prepack_blocked` 的输出与预期下标映射一致
  （用一组小形状枚举）。

## 7bis. W1 实现状态（2026-11-16）

已落地（未包含 emitter 标注与 prepack helper）：

- **参数标注**：函数参数上的 `xta.layout = #xta.layout<"channel_blocked">`；
- **共享谓词**：`include/tx81/Conversion/XtaToTx81/BlockedLayout.h` 的
  `tx81::isBlockedLayout` 同时识别 alloc 与参数标注，allocator 与 lowering
  共用；
- **allocator**：blocked B 不预留 `gemm_b_scratch`；verifier 拒绝转置 B、
  `N <= 64`、`N % 64 != 0`、以及逻辑形状不是 `[K, N]` 的参数；
- **lowering**：blocked 源的拷贝降成**一条** `tx81.rdma4d`：
  `count = rows × 64`、`iterations = [blocks, 1, 1]`、
  `strides = [K × 64, 0, 0]`（源是 blocked、目的 staging 也是 blocked，
  所以目的端按同一顺序紧凑排布）；
- **契约**：blocked 参数的 `xta.copy_region` 源偏移按 **blocked 元素坐标**
  给出（`block_base × K × 64 + row_base × 64`），由 emitter 在 W2 计算。

测试：`test_lower_prepacked_b_uses_one_large_run`（一条 rdma4d、无 b scratch、
`iterations=[2,1,1]`、`strides=[8192,0,0]`），以及 `N=100` 与转置 B 两个
负例。剩余 W2：前端 `prepack_blocked` helper、emitter 的 blocked 偏移计算、
设备端到端验证。

## 7ter. W2 实现状态（2026-11-16）

已落地：

- **helper**：`tilelang.tsingmicro.prepack_blocked(B)` 用 torch 的
  `reshape → permute → contiguous` 在 kernel 外生成 blocked 内存，保持逻辑形状
  `[K, N]`；校验 2D、`channel > 64`、`channel % 64 == 0`、contiguous。一次性
  成本，随权重生命周期摊销。
- **开关**：`TSM_PREPACKED_B=<参数下标>`（原型路径）。emitter 据此把 B staging
  标成 blocked 并计算 blocked 偏移；`--xta-spm-allocate=prepacked-b=<下标>`
  给参数打 `xta.layout` 标注；缓存键包含该环境变量。
- **修复一个潜在 bug**：whole-buffer 拷贝此前会命中 `fullyContiguous` 的 1-D
  快捷路径，把 row-major 数据写进 blocked staging。现在只要任一侧是 blocked，
  就不走 1-D 快捷路径。
- **测试**：设备端 `test_gemm_prepacked_b_device`（M=64, N=128, K=128，与 torch
  逐元素一致）；IR 级三条（大段 DMA、`N%64` 负例、转置负例）。

**`pass_configs` 形态暂不可用**：`T.annotate_pass_configs({"tl.tx81_prepacked_b":
1})` 会被 TVM 的 `PassConfigManager` 拒绝（未注册的 config key）。要支持它，需要
在 TileLang 的 config 注册表里新增一个 key（公共改动，一行），或改为 TS 自己的
函数属性。W2 先用环境变量，API 收敛留到后续。

## 7quater. W3 实测（2026-11-16，设备 28）

预打包后重新测 tile 与分组（f16，`dev_dbg/prepack/probe_prepacked_sizes.py`
与 `dev_dbg/pipeline/probe_group_m.py`）：

| 配置 | 2048³ | 4096³ | max_err |
| --- | --- | --- | --- |
| (256,512,512) 基线 | 1.006 ms | 6.91 ms | 0（2048³） |
| (256,512,512) 预打包 | 1.021 ms（+1.4%） | 7.21 ms（+4.3%） | 0 |
| (512,512,512) 基线 | 编译拒绝（3 MiB） | — | — |
| **(512,512,512) 预打包** | **0.787 ms（−21.9%）** | **5.26 ms（−23.8%）** | 0 |

分组（tile 256×512×512，2048³）：

| 配置 | 时间 |
| --- | --- |
| G=1 基线 | 0.992 ms |
| G=1 预打包 | 1.014 ms（+2.2%） |
| G=2 基线 | 0.798 ms |
| G=2 预打包 | 0.793 ms（中性） |

结论：

- **(512,512,512) 单 tile 被解锁**，且比 (256,512,512) 基线快约 22–24%，与 G=2
  的分组收益同量级，但不需要分组代码。SPM 占用 2560 KiB，剩 320 KiB。
- (256,512,512) 上预打包几乎中性（2048³ +1.4%，4096³ +4.3%），主要价值是省
  512 KiB 而不是提速；4096³ 的 +4.3% 值得后续确认是否来自 B 的
  `K × 64` 跨步读。
- 4096³ 的 `max_err=1.0` 在**基线**上同样出现，是 f16 输出相对 f32 参考的舍入，
  与本改动无关；预打包输出与基线逐元素相同。
- **G=3 仍不可行**：3A 768 K + B 512 K + 3C 1.5 MiB + a_scratch 256 K = 3 MiB；
  需要 A 也预打包（2816 KiB）才放得下。A 是 activation，每次调用预打包要多一次
  DDR 往返，V1 不做。

**实现修正**：预打包开关此前会顺带打开 K84 的 A blocked staging（把 A 也变成
慢的 per-block 拷贝），导致 (256,512,512) 预打包退化到 1.76 ms。现在 A 与 B 的
staging 开关完全独立（`TSM_BLOCKED_STAGING` 管 A，预打包管 B）。

## 7quinquies. A 预打包与 G=3 评估（2026-11-16）

把预打包扩展到参数列表（`TSM_PREPACKED_PARAMS=0,1`）后，A 也可以预打包，
测得分组收益：

| 配置（tile 256×512×512，2048³） | 时间 | 说明 |
| --- | --- | --- |
| G=1 基线 | 0.992 ms | |
| G=2，B 预打包 | 0.811 ms | |
| G=2，A+B 预打包 | **0.711 ms** | 去掉 A 的 channel norm |
| G=3，A+B 预打包 | **0.670 ms** | SPM 2816 KiB，可行 |
| G=3 相对 G=1 | −32.5% | |

但 **activation 预打包目前不可用**：

- `prepack_blocked(A)` 走 torch 的 `permute().contiguous()`，在设备上实测
  **333 ms（2048²，0.1 GB/s）**，比 GEMM 本身慢两个数量级。torch_txda 的
  非连续拷贝显然是退化实现。
- 即使换成带宽级实现（按 90 GB/s 估算，2048² 约 0.18 ms），G=3 的每调用总成本
  约 0.85 ms，仍慢于"只预打包 B 的 G=2"（0.811 ms）。
- 结论：activation 预打包**是否值得，取决于总时间**
  `prepack_cost + kernel_with_blocked_A < kernel_with_row_major_A`。按 §8.5d
  的实测，只有 f32 4096³ 成立（11.59 < 13.15 ms），f32 2048³ 与 f16/bf16
  全部为负。G=3 因此暂不启用。
- 唯一能让它普遍划算的方向是**把 blocked 输出做进产生 A 的那个融合 kernel**，
  而不是依赖额外的一趟 DDR 往返；这属于图级融合功能，不在本设计范围。
- 权重预打包不受影响：它是一次性成本，但仍建议后续换成 TileLang prepack
  kernel（333 ms → 预计 ~0.2 ms），避免加载大权重时出现秒级停顿。

**顺带修复的编译器 bug**：`xta-to-tx81` 重写函数签名（memref 参数 → args
指针）时没有清掉 `arg_attrs`，A（下标 0）的 `xta.layout` 会落到 `i64` 参数上，
stock `mlir-opt` 因未注册 xta dialect 而报错。现在签名重写后显式
`removeArgAttrsAttr()`。

**任务 2 结论**（`K×64` 跨步读）：把预打包源的拷贝改成"每个 block 一条 1-D
DMA"后 4096³ 仍是 7.21 ms，与一条 4D descriptor 相同，说明 `+4.3%` 来自访问
模式的局部性而不是描述符形态，可以接受。

## 7septies. 预打包实现：torch 太慢，需要 TileLang kernel（跟踪任务）

现在的 `prepack_blocked` 是纯 torch：

```python
weight.reshape(K, N // 64, 64).permute(1, 0, 2).contiguous().view(K, N)
```

`permute` 只改 view，真正的数据搬动在 `.contiguous()`。torch_txda 对
"非连续 → 连续"的拷贝走的是退化实现：

| 权重 | 时间 | 有效带宽 |
| --- | --- | --- |
| 2048² f16（8 MB） | 333.6 ms | 0.1 GB/s |
| 4096² f16（32 MB） | 1285.8 ms | 0.1 GB/s |

设备 DMA 能到约 90 GB/s，差约 900 倍。

**为什么现在可以先接受**：权重只在模型加载时 prepack 一次，之后所有调用复用；
它不影响推理延迟。但 4096² 的权重要 1.3 s，权重多时加载会到分钟级，不能长期
这样。

**目标实现（跟踪任务）**：用一个普通 TileLang kernel 完成同样的重排，走 DMA：

1. 按 block b 处理：读 DDR 中 `[k, b*64 : (b+1)*64]`（每行 64 个元素，源
   stride = N），写到 blocked 偏移 `b*K*64 + k*64`（连续）；
2. 用 `T.copy` 经 SPM staging 完成（DDR → SPM → DDR），不做逐元素拷贝；
3. 成本是"读一遍 + 写一遍"DDR：2048² 约 **0.18 ms**，4096² 约 **0.7 ms**；
4. 按 (K, N) 特化并复用 `tilelang.jit` 的缓存；`prepack_blocked` 在有设备时
   调用该 kernel，没有设备/无法编译时回退到 torch 路径。

**实现（2026-11-16，已完成）**：`tilelang/tsingmicro/kernels/prepack_kernel.py` 的
`prepack_kernel`，一个 block 处理 `rows x 64` 的通道切片：

```text
T.copy(src[by*rows, bx*64], tile)          # DDR -> SPM，rows 行
T.copy(tile, dst[bx*K + by*rows, 0])       # SPM -> DDR，连续 rows*64
```

`prepack_blocked` 在 txda 张量上调用它（按 (shape, dtype) 缓存编译结果），
CPU/不支持的形状或编译失败时回退 torch。实测（含输出分配，不含首次编译）：

| 权重 | kernel | torch 路径 | 加速 |
| --- | --- | --- | --- |
| 2048² f16 | **0.434 ms**（39.6 GB/s） | 333.6 ms | ~770× |
| 4096² f16 | **1.337 ms**（50.5 GB/s） | 1285.8 ms | ~960× |

读取粒度是每个 block 的 64 个元素（f16 即 128 B），所以有效带宽是 40–50 GB/s
（f32 大 shape 可达 79.5 GB/s），而不是 DMA 峰值 ~90 GB/s。

**"整行读、再在 SPM 内重排" 的尝试（2026-11-17）**：先读整行 `rows × N`
（4 KB 行，带宽更好），再在 SPM 内按 64 元素块重排后写回 blocked 位置。结论是
**收益上限很小**，暂不做：

- SPM 内的数据重排本身有指令路径——`tx81.gatherscatter`（reduce 压缩、
  channel norm 余数块都在用），所以不是"没有指令"。
- 但 `copy_region` 要求"一侧是整块 buffer"，v2/v3 两种写法（BufferRegion 子块
  SPM→SPM、`big[0,b*64] → small` 再写回）都被这条约束挡住；要用必须新暴露一个
  TileLang 层的 gather-scatter op（TS 后端自有，不动公共实现）。
- 实测收益上限：整行 DDR→SPM→DDR 纯拷贝（2048² f16、rows=16）为
  **0.283 ms / 59.3 GB/s**，而现行 per-block 版本是 0.412–0.430 ms /
  39–41 GB/s。也就是说即使重排零成本，也只有 **~1.5×**；叠加 gather-scatter
  的片上开销后现实约 **1.2–1.4×**。
- 这 1.2–1.4× 不改变 per-call 结论（§8.5d）：f16/bf16 的 A 预打包仍为净亏，
  f32 4096³ 的净赚只从 +1.56 变成约 +1.7 ms。

一句话：当前实现在**不新增语言层 op** 的前提下已接近可行上限；再快需要把
gather-scatter 作为通用能力暴露出来，而不是为 prepack 加特例。注意这只改善
prepack 自身的耗时，不改变"activation 预打包作为独立步骤是否划算"的结论。

## 8. 分阶段落地

| 阶段 | 内容 | 验收 |
| --- | --- | --- |
| **W1** | 参数布局标注 + verifier + allocator/lowering 跳过 norm；手工构造 blocked 输入 | IR 断言；设备与 torch 一致；slack peak 1.5 MiB |
| **W2** | 前端 `prepack_blocked` helper 与 prepack kernel | prepack 单元测试；端到端设备测试 |
| **W3** | `(512,512,512)` 与 G=2 实测 | 时间与搬运字节；G=3 评估（需 A 也 blocked） |
| **W4**（可选） | adapter 自动 prepack + 缓存 | 缓存失效负例；性能不退化 |
| **W5** | TileLang prepack kernel 替换 torch 的 permute（§7septies） | 已完成：0.434 / 1.337 ms，逐元素一致 |

## 9. 风险

| 风险 | 后果 | 缓解 |
| --- | --- | --- |
| 调用方传未 prepack 的张量 | 静默错数据 | 显式 API + 文档 + 负例；debug 模式加一次布局自检 |
| prepack 成本 | 首次多一次 DDR 往返 | 权重静态，一次性；不做 activation |
| 布局定义漂移 | 编译器与 helper 不一致 | 布局映射只定义一处（helper），测试用枚举下标 |
| 与 num_stages 交互 | 每槽都是 blocked，尺寸不变 | 槽轮转逻辑无需改，测试覆盖 s2 |
| 只省 B，收益受限 | `(256,512,512)` 只到 1.5 MiB | 主要收益在 `(512,512,512)`；A 预打包另议 |

## 10. 开放问题

1. A（activation）是否值得预打包？每次调用都要一次 DDR 往返，只有当 tile 大到
   G=3 时才有意义。
2. 转置 B（channel = K）的 blocked 布局是否直接支持，还是 V1 只做非转置？
3. `prepack_blocked` 的 workspace 由谁分配、何时释放？跨调用复用需要显式生命周期。
4. adapter 自动缓存的失效条件能否可靠表达（例如只接受 `static_weight=True`）？
5. int8 的 materialize 路径是否迁移到同一机制（它今天也占一份 scratch）。

## 11. 参考

- [`tsm_mlir_tx81_spm_allocator.md`](tsm_mlir_tx81_spm_allocator.md)
- [`tsm_mlir_tx81_spm_lifetime.md`](tsm_mlir_tx81_spm_lifetime.md)（P2/P2b 探针）
- [`tsm_mlir_tx81_dma.md`](tsm_mlir_tx81_dma.md) §7（4D 描述符语义）
- [`tsm_mlir_tx81_gemm_constraints.md`](tsm_mlir_tx81_gemm_constraints.md) §3.1
