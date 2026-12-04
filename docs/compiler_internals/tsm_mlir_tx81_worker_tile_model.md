# TX81 的 tile / worker / 队列 / kernel 执行模型

记录 TX81 的硬件执行模型与 grid 派发规则。**本版（2026-11-13）依据
`tx81_kcore` 固件源码复核，修正了此前"3 个 worker、tile 与 worker
非一一对应"的误读。**

Last updated: 2026-11-13.

相关文档：[`tsm_mlir_tx81_barrier_sync.md`](tsm_mlir_tx81_barrier_sync.md)
（barrier 规则）、[`tsm_mlir_tx81_pipeline.md`](tsm_mlir_tx81_pipeline.md)
（排空代价）、[`tsm_mlir_tx81_gemm_layout_native.md`](tsm_mlir_tx81_gemm_layout_native.md)
（布局原生 staging）。

## 1. 结论先行

| 问题 | 答案 | 依据 |
| --- | --- | --- |
| 一个 tile 对应几个 worker？ | **1:1**。每个 tile 内部有一个 RISC-V C908（双硬件线程 SMP），跑一份独立的 kcore 固件实例，拥有自己的 SPM 窗口、ringbuffer 和 NCC | `tx81_kcore/tx8-yoc-rt-thread-smp/doc/design.md` §2.3 |
| 发往某 tile 的命令走哪个 worker？ | **由该 tile 自己的 kcore 实例下发**，不存在"挑选空闲 worker"的机制，也不存在跨 tile 路由 | `main_kcore.c` `main_process()` 每实例一个主循环 |
| 指令里的 `I_WORKER0/1/2` 是什么？ | tile **内部**的寄存器窗口选择（`NCC_ADDR + (workerid % 3) << 20`），不是选 tile。三个编译器（TileLang / Triton / kcore）都**从不设置**，恒为 0 | `instr_def.h:292`；全仓 grep 无使用点 |
| 谁决定 block 落在哪个 tile？ | kcore 固件的 `get_blocks()`：按本 tile 的 `tile_id` **静态切分** grid，不抢占、不负载均衡 | `triton_dev.c:369` |
| barrier 会跨 tile 同步吗？ | **不会**。`RcsWaitfinish` 只轮询本 tile 的 `task_done` | `barrier.c`、`instr_adapter.c:3169` |

## 2. 拓扑示意

### 2.1 芯片级：16 个自包含的 tile 实例

```text
一颗芯片（FG 全好片）：4 x 4 = 16 个 tile，每格是一个独立实例
┌──────────┬──────────┬──────────┬──────────┐
│  tile 0  │  tile 1  │  tile 2  │  tile 3  │
├──────────┼──────────┼──────────┼──────────┤
│  tile 4  │  tile 5  │  tile 6  │  tile 7  │
├──────────┼──────────┼──────────┼──────────┤
│  tile 8  │  tile 9  │ tile 10  │ tile 11  │
├──────────┼──────────┼──────────┼──────────┤
│ tile 12  │ tile 13  │ tile 14  │ tile 15  │
└──────────┴──────────┴──────────┴──────────┘
   每个格子里都跑着一份完整的 kcore 固件实例（不是共享一个 OS）
   片内一维编号  tile_id_in_chip = (x % 4) * 4 + (y % 4)
```

### 2.2 tile 内部：一个 kcore 实例 = 一个 worker

```text
┌───────────────────────── tile N ──────────────────────────┐
│                                                            │
│  RISC-V C908  (2 个硬件线程, RT-Thread SMP)                │
│    │                                                       │
│    ├─ ringbuffer  <- host/AP 下发 T_TRITON_RUN 等消息      │
│    ├─ 独立堆 / dynlib 算子副本 / tile ID / 日志区          │
│    │                                                       │
│    └─ NCC 分发器  (本 tile 独有)                           │
│         queue 内: 顺序发射                                  │
│         queue 间: Round-Robin                              │
│         只调度"队首且依赖已解除"的指令                       │
│         依赖检测: SPM 48 逻辑 bank / DMA 16 条地址历史       │
│         ┌──────┬──────┬──────┬──────┬──────┬────────┐      │
│         │  CT  │  NE  │ RDMA │ WDMA │ TDMA │ SCALAR │      │
│         │ 深 6 │ 深 6 │ 深 6 │ 深 6 │ 深 4 │  深 4  │      │
│         └──────┴──────┴──────┴──────┴──────┴────────┘      │
│                                                            │
│  SPM 3 MiB (0x000000 - 0x300000)，本 tile 独有              │
│  Mailbox / 远端 SPM / DTE  <-> 其他 tile                    │
└────────────────────────────────────────────────────────────┘
```

**对应关系：tile : worker = 1 : 1，全芯片共 16 个 worker。**

- "worker" 是**执行上下文**（一个 RISC-V 核 + 一套 NCC 队列），不是共享资源池。
- 不存在"挑选空闲 worker"或跨 tile 路由：发往 tile N 的命令，由 tile N 自己的
  kcore 实例通过它自己的 NCC 下发。

### 2.3 命令如何到达特定 tile

两件事必须分清：

| 身份 | 来源 | 谁决定 |
| --- | --- | --- |
| **哪个 tile** | 硬件寄存器 `SCFG_TILE_ID_ADDR`（`0x6A0058`），按物理位置给出 | 芯片/固件；编译器不参与 |
| **哪个 worker 窗口** | 指令 bits 8-9（`I_WORKER0/1/2`） | 编译器；三个编译器都恒填 0 |

发往 tile N 的命令由 tile N 自己的 kcore 实例、经它自己的 NCC 下发，
不存在"挑选空闲 worker"或跨 tile 路由。完整派发链路见 §3。

片内一维编号：`tile_id_in_chip = (x % 4) * 4 + (y % 4)`，取值 0–15
（`riscv_api.c:787`）。PG（部分好片）时坏 tile 被跳过，实际参与数由 host
下发的 `D_TILE_ID_MAP` 决定，代码按 8 tile 一组处理（`PG_TILE_NUM=8`），
**不要在固件或算子里硬编码"16 个好 tile"**。

## 3. 一次 kernel 启动发生了什么

```text
host / AP
  │  ringbuffer 消息（T_TRITON_RUN：grid_size_{x,y,z} + args）
  ▼
每个 kcore 实例（16 个都收到同一条消息）
  │
  ├─ get_blocks(gx, gy, gz)      // 按本 tile 的 tile_id 静态切分
  │    · total = gx*gy*gz >= 16 : blocks_per_tile = total/16，remain = total%16
  │      tile t 取连续一段 [t*per + min(t,remain), ... + per + (t<remain))
  │    · total < 16            : 只有 t < total 的 tile 各拿 1 个 block，其余 0 个
  │
  ├─ for each 分配的 block:
  │    __set_pid(x, y, z)        // 写入本 tile SPM 的 TRITON_PID_ADDR
  │    kernel_func(args_data)    // 跑整个 kernel 体；__get_pid(axis) 读该 SPM 槽
  │
  └─ 通过 MHU 回报完成
```

代码锚点：`product/unity/fw/triton_dev.c` 的 `get_blocks()`（:369）、
`__set_pid()`（:349）、`process_triron_run_packet()` 的 block 循环（:481）、
`main_kcore.c` 的 `main_process()`（:393）。

由此得到两条对编译器直接有用的结论：

1. **并行度上限是 min(总 block 数, 16)**。总 block 数 < 16 时，多出来的 tile
   完全空闲；总 block 数 > 16 时，每个 tile 用同一个核**顺序**跑完自己那段。
   例如 4096³ / tile 512 → 8×8 = 64 个 block → 每个 tile 跑 4 个。
2. **block 到 tile 是静态绑定**，同一个 block 的 pid 由固件写入 SPM，所以
   `__get_pid(0/1/2)` 在同一 tile 内是准确的，不需要考虑抢占。

### 3.1 block 到 tile 的静态切分

`get_blocks()`（`triton_dev.c:369`）不调度、不抢占，只做等分：

| 总 block 数 `T = gx*gy*gz` | 每个 tile 分到的 | 空闲 tile 数 |
| --- | --- | --- |
| `T >= 16` | `T/16` 个（前 `T%16` 个 tile 各多 1 个） | 0 |
| `T < 16` | tile `t < T` 分 1 个，其余 0 个 | `16 - T` |

示例（每行是一次 launch 的分布）：

| grid（block 数） | tile 0 | tile 1 | … | tile 15 | 说明 |
| --- | --- | --- | --- | --- | --- |
| (1, 1, 1) = 1 | 1 | 0 | 0 | 0 | 只用到 1 个 tile |
| (4, 1, 1) = 4 | 1 | 1 | 1（tile 0-3） | 0 | 12 个 tile 空闲 |
| (4, 4, 1) = 16 | 1 | 1 | … | 1 | 全部 tile 各 1 个 |
| (8, 8, 1) = 64 | 4 | 4 | … | 4 | 每 tile 顺序跑 4 个 block |
| (64, 64, 1) = 4096 | 256 | 256 | … | 256 | 每 tile 顺序跑 256 个 |

**对 perf 的含义**：block 数少于 16 时，缩小 tile 尺寸（增大 block 数）通常
比放大 tile 更划算——多出来的 tile 是白给的并行度。

## 4. worker 在硬件里的真实含义

指令类型字段的低 8 bit 选引擎，bits 8-9 选 worker 窗口：

```c
// instr_def.h
typedef enum OP_INSTR_WORKER {   // instr_type = I_CGRA | I_WORKER1
    I_WORKER0 = 0x0000, I_WORKER1 = 0x0100, I_WORKER2 = 0x0200,
} OP_INSTR_WORKER;

// RcsExecute：低 8 bit 分派引擎
switch ((uint8_t)inter_type) { case I_CGRA: __execute_ct(...); ... }

// 各 executor 取窗口号
uint32_t workerid = (*(uint32_t *)instr >> 8) & 0x3;
set_ncc_reg(workerid, GR_CT_SRC0_ADDR, ...);
// set_ncc_reg: index + NCC_ADDR + ((uint64_t)(workerid % 3) << 20)
```

- 窗口落在**本 tile 的 NCC 地址空间内**（`NCC_ADDR + 0x10_0000 * n`），
  所以"worker"是 tile 内部的执行上下文选择，不是选 tile。
- `I_WORKER1/2` 在 TileLang CRT、Triton CRT、kcore 固件中**均无使用点**，
  实际恒为窗口 0。tile 内是 双硬件线程 SMP，这两者的对应关系固件未暴露。

> **修正记录**：`tsm_mlir_tx81_barrier_sync.md` §2 与 Triton 的
> `tsingmicro-ncc-dispatch-model.md` §2 曾记录"C908MP 上 3 个 Kernel，每个
> Kernel 对应一个 worker"。按 kcore 固件源码，这句话描述的是**tile 内部**
> 的寄存器窗口/上下文，而不是芯片级 worker；芯片级并行单元是 16 个 tile
> 实例。该两处已按本节更正。

## 4bis. "队列内顺序"不等于"顺序完成"

这是最容易误读、也最影响正确性的一点，单独说明。

### 4bis.1 只保证发射顺序

手册对 NCC 的描述是：

> queue 内顺序发射；queue 间 Round-Robin；**只有 head 且"依赖解除"的指令才参与调度**。

"顺序发射"约束的是**下发次序**。CT / NE / RDMA / WDMA 都是**异步引擎**：
一条命令发射后引擎立刻开始工作，软件可以立刻下发下一条，编译器不会等它完成。
因此：

```text
CT queue:  gather#1 (写 SPM[X])  --发射-->  gather#2 (读 SPM[X]) --发射-->
             │                                  │
             └── 引擎内部可能重叠 / 乱序完成 ─────┘
```

**同队列、同 SPM 区间的写后读（RAW）或写后写（WAW）不会自动安全。**

### 4bis.2 唯一保障是依赖检测，而它有界

把两条"先写后读"排成正确顺序的唯一机制，是 NCC 的**"依赖解除"**判定：

| 层级 | 是否保证同 SPM 的先后 |
| --- | --- |
| queue 内 | **否**（只保证发射序，异步引擎可重叠） |
| queue 间（同 worker） | **否**（Round-Robin） |
| 依赖检测（SPM 逻辑 bank / DMA 地址历史） | **是，唯一保障** |
| 跨 tile | 否（无共享） |

依赖检测是**有界窗口**：手册写明"SPM 分 48 个逻辑 bank、DMA 存 16 条地址
历史"。窗口之外的依赖不受保证。

### 4bis.3 已知的三个危险情形

| 情形 | 后果 | 我们的处理 |
| --- | --- | --- |
| 同队列、同 SPM、写后读/写后写 | 依赖漏判 → 错值或 hang | `R2c gap-alias-sync`：连续缺口 op 的 SPM 区间重叠时**拆组插 barrier** |
| 跨队列（CT→NE 等）、同 SPM | 同上 | `R2`：缺口 op 后的第一个数据 op 前插 barrier |
| 每轮命令数超过 16 条地址历史 | 依赖漏判（K64 的怀疑根因） | 目前靠"缺口 op 后一律同步"规避；长期应消除缺口 op 本身 |

### 4bis.4 因此编译器不能依赖"同队列"来省同步

如果把"同队列顺序"理解成"顺序完成"，就会错误地认为 CT 队列里连续两条
gather（一条写紧凑输出、一条读同一区间）是安全的。实际必须依赖窗口检测，
而窗口有界、覆盖范围未文档化。所以正确做法是二选一：

- **保守**：区间重叠就插 barrier（现状的 R2c）；
- **根治**：让这类成对的读写不出现在同一区间（消除 gap op，见
  `tsm_mlir_tx81_gemm_layout_native.md`）。

### 4bis.5 待厂商确认

1. 同一 cmd queue 内两条命令访问同一 SPM 区间（写后读 / 写后写）时，NCC 是否
   保证顺序？
2. 该保证是否覆盖 **CT 类**（gather / scatter / channel norm）命令，还是只覆盖
   RDMA/WDMA 这类 DMA？
3. 16 条历史的条目按**命令**还是按 **descriptor** 计？CT 类是否共用同一窗口？
4. 窗口溢出后的策略：覆盖最旧条目，还是不再检查？

这四点直接决定"能否安全地减少 barrier"，是 `gap-window` 方案能否成立的前提。

## 5. 队列与引擎的对应

| 队列 | 指令 | 编译器里对应的 op |
| --- | --- | --- |
| CT | `I_CGRA` | `tx81.addvv/addvs/...`、`channel_norm`/`dechannel_norm`（内部 DataMove gather-scatter）、`gatherscatter`、`memcpy`、`memset` |
| NE | `I_NEUR` | `tx81.gemm` |
| RDMA / WDMA | `I_RDMA` / `I_WDMA` | `tx81.rdma1d` / `rdma4d`、`wdma1d` / `wdma4d` |
| TDMA | `I_TDMA` | `tx81.nchw2nhwc`（实验） |
| SCALAR | `I_SCALAR` | RISC-V CPU 直接读写 SPM（`llvm.load/store`，绕过 NCC） |

跨队列的 SPM 依赖由 NCC 检测：**SPM 按 48 个逻辑 bank**、**DMA 按地址
overlap 保留 16 条历史**。48 bank 粒度约 3 MiB / 48 ≈ 64 KB，所以不重叠的
区间也可能被串行化——只损失性能，不会错。

## 6. 对编译器的四条硬约束

1. **SPM 容量按 tile 计算**：`xta-spm-allocate` 在每个 `func.func` 内重置
   offset，只做单 tile 检查，不能把 16 个 tile 相加。
2. **barrier 只影响本 tile**：`__Barrier() = RcsWaitfinish()` 轮询本 tile 的
   `task_done`，没有 per-queue 等待原语（`RcsWaitfinish_bywork` 是按硬件线程，
   `RcsStream::WaitStream` 只有声明无实现）。因此"每条 barrier = 本 tile 一次
   全排空"，代价模型按 tile 计即可。
3. **grid 小于 16 会浪费 tile**：小于 16 个 block 时其余 tile 完全空闲。
   若某 shape 的 block 数 < 16，缩小 tile 尺寸往往比放大更划算。
4. **跨 tile 数据交互只能靠显式机制**：tile 之间是"消息 + DMA"的分布式
   协作（Mailbox/DTE/P2P），原子区域必须用 `__AtomicBarrierIn/Out` 的临界区，
   `__Barrier` 不能同步其他 tile。

## 7. 已解决的历史疑问

| 曾经的怀疑 | 结论 |
| --- | --- |
| "grid.x == 1 && grid.y > 1 会丢 block" | **不成立**。原生 `(1,4,1)` launch 实测 4 个 block 全跑（原子计数验证）。早期症状的真因是 `xta.copy_region` 全连续分支丢弃动态偏移，已修（见进度文档 2026-11-13） |
| "一个 worker 的队列可能装着发往不同 tile 的命令" | **不成立**。每 tile 一个 kcore 实例、一个 NCC，命令只作用于本 tile |
| "barrier 可能跨 tile 同步" | **不成立**。`task_done` 是 tile 内的寄存器位 |

## 8. 源码锚点

- 执行实例与拓扑：`tx81_kcore/tx8-yoc-rt-thread-smp/doc/design.md` §2.3
  （16 实例、双硬件线程 SMP、协作式并行、PG 8 tile 一组）。
- 派发与 block 切分：`product/unity/fw/triton_dev.c`（`get_blocks` :369、
  `__set_pid` :349、`process_triron_run_packet` :481）、
  `product/unity/fw/main_kcore.c`（`main_process` :393）。
- tile 身份：`components/oplib_tx81/riscv/riscv/src/riscv_api.c`
  （`get_tile_id_in_chip` :787、`find_idx_in_map_tbl` :774）、
  `riscv/include/kuiper_common.h`（`SCFG_TILE_ID_ADDR = 0x6A0058`）。
- 指令与队列：`tx81-intrisic/instr_rcs1/include/instr_def.h`
  （`OP_INSTR_TYPE`、`OP_INSTR_WORKER`）、`instr_adapter.c`
  （`RcsExecute`、各 `__execute_*`）、`instr_adapter_plat.h:527`
  （`set_ncc_reg` 宏）。
- barrier 粒度：`tilelang/tsingmicro/crt/lib/Tx81/barrier.c`、
  `instr_adapter.c` 的 `RcsWaitfinish`。
