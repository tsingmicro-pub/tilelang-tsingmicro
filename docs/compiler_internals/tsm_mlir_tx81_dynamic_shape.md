# tx81 动态 shape 现状与支持计划

状态：Phase 0–3、Phase 4a（`xta.loop`）与 Phase 4b（动态 extent 作为值、
`copy_1d` 部分尾块、varlen 段边界）均已实施，见 §4。余项只有动态流水线、
stride 化的部分尾块，以及引擎写段表时的显式 drain。
所有"不支持"的结论都用最小 kernel 复现过（§2，探针见 §7）。

## 1. 结论摘要

tx81 后端目前是**全静态**编译模型：buffer 形状、循环上界、grid 维度、copy
extent 全部要求在编译期是常量。动态 shape 不是"某处漏了支持"，而是**四个层次各自
独立地要求常量**，且 kernel ABI 目前根本没有传递标量的通道。

按阻塞难度，四个层次是：

| 层 | 位置 | 现状 | 能否自行推进 |
| --- | --- | --- | --- |
| L1 buffer 形状 | emitter `_buffer_shape` | **Phase 3 支持 global buffer 的外层轴**；SPM 与内层轴仍拒绝 | 已修（部分） |
| L2 grid 维度 | `txda` adapter `_grid_dims` | **Phase 2 支持由 buffer 形状驱动的符号 grid**；游离变量仍明确报错 | 已修 |
| L3 标量参数 | `xta-to-tx81` kernel-parameter 检查 | **Phase 1 已支持整数标量**（原为 `must be memref buffers`） | 已修 |
| L4 循环/extent | emitter `_static_extent`、`_static_value` | **Phase 4 起运行期串行循环可用**（`xta.loop`）；copy extent 仍需常量 | 已修（循环部分） |

L2 原先是一个**静默错误**：`T.dynamic("blocks")` 能编译通过，但 adapter 的
`_grid_dims` 只接受 `tirx.IntImm` 并退回 `grid=[1,1,1]`，于是 kernel 只跑一个 block，
其余输出不被写。2026-11-25 的 Phase 0 已把它改成启动前的 `ValueError`（§4）。

## 2. 实测边界

四个最小 kernel（`dev_dbg/tileops_tsm/probe_dynamic_shape.py`）：

| 写法 | 当前结果 |
| --- | --- |
| `T.Tensor((T.dynamic("m"), 128), f32)` + `T.alloc_shared((64,128))` | `EmitError: T1 emitter requires static shapes for buffer 'A'` |
| `with T.Kernel(T.dynamic("blocks")) as bx` | **编译通过**；TIR 里 `blocks` 是函数体内声明的自由变量，adapter 取不到 ⟹ grid 退回 `(1,1,1)` |
| 标量参数 `n: T.int32` 用于 `T.copy(A[n], a)` | `tsm-opt` 报 `T1 kernel parameters must be memref buffers` |
| `for _ in T.serial(steps)`，`steps: T.int32` | `EmitError: T1 emitter requires a static loop extent` |

补充事实：

- 动态 grid 的 kernel 在设备上**会启动失败**（`txLaunchKernel failed with TX error
  0x45000001` / `HPGR: invalid Function`），不是悄悄算错——但它失败在运行期、
  报错信息与 "grid 维度为 1" 毫无关系，排查成本高。
- 静态 grid 的同一段代码在设备上正常，说明上述失败是动态 grid 独有的。
- `T.Parallel` 的 extent、`T.copy` 的 region extent 同样走 `_static_extent_value` /
  `_static_value`，因此即使只做 L1，tile 内循环仍需常量。

## 3. 为什么现在必须静态

三个结构性原因，按改动成本排序：

### 3.1 kernel ABI 只传指针

`src/tsingmicro/lib/Conversion/XtaToTx81/XtaToTx81.cpp` 把 kernel 入口改写成
"一个 `i64` 的 `void *args`，槽位 i 存第 i 个参数的 64 位地址"，并且对每个参数
**强制要求 `MemRefType` 且 `hasStaticShape()`**。`runtime.py` 的
`TxdaModule.launch(*arguments)` 只在 Python 侧把 `data_ptr()` 打包成 64 位值。

后果：没有任何槽位可以承载"运行期才知道的整数"。标量参数、动态 extent、动态
grid 维度都缺这条通路。

### 3.2 SPM 分配是编译期算术

`XtaSpmAllocate.cpp` 用 `memrefType.getNumElements()` 逐个累加算出
`allocation.offset`，并把结果写成 `IntegerAttr`。动态维度无法参与这个算术。

不过——**tile 的 SPM 占用只需静态**，DDR 侧 buffer 不必。`AllocOp` 的 verifier
只校验 `alignment`/`layout`，没有校验静态形状；静态形状要求只出现在
`XtaSpmAllocate`（它把 DDR buffer 也算进 `ddrOffset`，那里用的是同一个
`getNumElements()`）。

### 3.3 每个 tile op 的 extent 都写死

`xta.copy_region` 的 `extents`/`strides` 是 `DenseI64ArrayAttr`，
`xta.elementwise` 的 tile 形状来自 memref 类型。这些在 MLIR 里是**属性**，
不是 SSA 值。

## 4. 支持计划

分四阶段，每阶段都能独立交付并回归，不必等全部完成。

### Phase 0：堵住静默错误 —— **已实施（2026-11-25）**

**目标**：动态 grid 不再静默降级。

- `txda/adapter.py::_grid_dims` 遇到非 `IntImm` extent 时抛 `ValueError`，
  信息里点明"动态 grid 需要尚不存在的标量参数 ABI"。
- 测试（`testing/python/tsingmicro/test_tsingmicro_jit.py`）：
  `test_dynamic_grid_is_rejected` 断言该错误；`test_static_grid_reports_its_extents`
  锁定静态 grid 仍为 `(1, 1, 1)`。
- 回归：`test_tsingmicro_jit.py` 16 passed；`tileops_tsm` 的 507 个用例都是静态 grid，不受影响。
- 探针复测：`dynamic-grid` 现输出
  `ValueError: the txda backend needs a static launch grid ...`，不再是 `compiled`。
- 为什么只做报错：动态 grid 必须在启动前求出维度，这需要 Phase 1 的标量参数通路；
  在此之前把静默错误变成显式错误，是唯一安全的选择。

### Phase 1：标量参数 ABI —— **已实施（2026-11-26）**

**目标**：kernel 能接运行期整数，供后续各阶段使用。**已达成**。

1. `XtaToTx81.cpp`：kernel 参数检查接受 `IntegerType`（i8/i16/i32/i64）；`args` 槽位
   仍按 64 位打包，buffer 参数把槽位当地址，整数参数把槽位**当值**再 `trunc` 回声明
   宽度。原参数的 use 全部替换成加载值，使原参数变成死值——末尾原有的"参数仍有使用"
   检查因此仍然成立，函数签名照旧收敛成单个 `args` 指针。
2. `runtime.py` 无需改动：`launch` 早已把任意 `int` 按 64 位槽位打包。
3. emitter 无需改动：`_bind_params` 早已为非 buffer 参数发出 `builder.scalar_param`，
   `_linear_index` 早已把 `Var` 落成 `(handle, 1)` 的线性项。
4. 测试（`testing/python/tsingmicro/test_tsingmicro_jit.py`）：
   `test_integer_scalar_parameter_reaches_the_kernel` 用 `A[n * 64]` 的偏移，
   在 n=0/3/15 三个值上逐元素比对。`test_tsingmicro_jit.py` 17 passed。
5. 探针：`dev_dbg/tileops_tsm/probe_scalar_param.py`，从 `tsm-opt: must be memref
   buffers` 变为 `compile: ok`。

**仍然缺**（属于 Phase 3/4，不在本阶段）：

- **extent 仍是属性**。`xta.copy_region` 的 `extents`/`strides` 是
  `DenseI64ArrayAttr`，所以"偏移可以是标量"已经成立，而"这次搬多少个元素"还不行。
  动态 shape 的 buffer 需要后者，故 Phase 3 仍要新增 SSA extent 操作数。
- 非整数标量（f32 参数）没有接通：槽位按 64 位装，需要位模式转换的约定。

### Phase 2：动态 grid —— **已实施（2026-11-26）**

**目标**：grid 轴可以由输入决定，而不必重新编译。

1. `txda/adapter.py::_grid_dims`：常量轴落成 `int`，其余轴**保留表达式**
   （如 `T.ceildiv(m, 64)`），不再要求轴本身就是 `Var`。
2. adapter 构造时收集每个 buffer 参数的符号 extent（名字 → `(parameter, axis)`）。
   grid 表达式里出现的每个 `Var` 都必须由某个 buffer 形状命名，否则立刻抛
   `ValueError`。这条检查保留了 Phase 0 的"不静默降级"：`T.dynamic("blocks")`
   这种游离变量没有任何张量能给出值，仍在编译期被拒。
3. `_grid_at_launch`：从调用张量的 shape 读出符号 extent，替换进 grid 表达式，
   用 `arith.Analyzer.simplify` 折成常量后填入 `Dim3`。因此 `ceil(m / 64)` 这类
   由 tile 尺寸导出的 grid 无需调用方额外传值。
4. 测试：`test_dynamic_extent_drives_the_grid_and_the_region` 用同一份编译产物
   跑 rows ∈ {64, 128, 192}；`test_dynamic_grid_is_rejected` 锁定游离变量被拒。

### Phase 3：DDR buffer 的动态外层维度 —— **已实施（2026-11-26）**

**目标**：`A: T.Tensor((m, 128), f32)` 可接受任意 `m`，tile 仍是静态 `(64,128)`。

关键观察（§3.2）：**只有 SPM tile 需要静态**。因此方案是"tile 静态、buffer 动态"：

1. emitter `_buffer_shape`：global buffer 的**最外层**维度可为符号，在 MLIR 类型里
   写成 `kDynamic`；其余轴仍须常量。只允许一个动态轴且在 axis 0——内层维度的
   extent 会乘进前序轴的 stride，而 stride 目前是编译期整型乘数。SPM tile 仍由
   `_shape` 拒绝，`xta.alloc` 的 verifier 不变。
2. `TileBuilder::bufferParam` 接受 `ShapedType::kDynamic`（`src/tsingmicro/builder/TileBuilder.cpp`）。
3. `XtaSpmAllocate` 不需要改动：它只处理 `xta.alloc`（SPM 与 scratch），kernel
   参数不参与 `ddrOffset`。
4. `XtaToTx81`：kernel 参数允许动态 memref（要求 identity layout），并在
   `BufferInfo` 上记 `dynamic`。除 `xta.copy_region` 外，任何把这个 buffer 当
   整块按 `count` 搬运的 op 都在 lowering 前报错，避免零长度传输被当成成功。
5. 地址算术不需要符号 extent：region copy 的元素数来自静态 extents，行 stride
   来自静态内层维度，起点是 program id 加常量。用符号 extent 本身做下标
   （`A[m - 1]`）仍被 `_region_info` 拒绝。
6. 动态 extent 通过**尾部标量参数**进入设备（Phase 4b）：发射器在声明参数之后
   按首次出现顺序绑定额外的标量，adapter 在启动时从调用张量追加同名值。Phase 3
   时设备代码不读它，所以当时没有绑定；现在它是循环上界与条件的合法值。
7. 测试：`test_dynamic_extent_drives_the_grid_and_the_region`（同一编译产物、随机
   数据、多尺寸）；`test_symbolic_inner_extent_is_rejected` 锁定内层符号轴被拒。

这一阶段同时解锁：TileOPs 侧所有"外维由输入决定"的 elementwise/norm/reduce
（此前每个 shape 编译一个 kernel）。只要求内层维度静态，是因为 GEMM/通道归约的
tile 本来就把内层固定。

### Phase 4a：运行期串行循环 `xta.loop` —— **已实施（2026-11-26）**

**目标**：`T.serial(steps)` 与 `T.serial(T.ceildiv(n, 64))` 不再要求常量上界。

1. dialect：新增 `xta.loop`（一个 i64 upper 操作数，body 是单块
   `^bb0(%i: i64)`，以 `xta.yield` 结束）与 `xta.yield`；verifier 校验块参数和
   终止符。`xta-to-tx81` 把它变成 `scf.for`（无 iter_args：所有状态都经 tile
   buffer 跨迭代传递）。
2. builder：`loop_begin(upper)` / `loop_end()`（可嵌套，保存/恢复 insertion
   point）与 `index_div(value, divisor)`；Python 侧 `xta.loop` 的发射只需要这三个
   原语。
3. emitter：串行循环的 extent 不是 `IntImm` 时走 `_emit_dynamic_for`，不再展开。
   上界必须是已知标量（kernel 标量参数、program id）的仿射表达式，或它除以正常
   数：`steps`、`ceildiv(n, 64)`（TVM 会把它规范成 `(n + 63) >> 6`）都支持。
   动态 buffer extent（`T.serial(m)`）还不是 kernel 内的值，明确拒绝。
4. barrier：`tx81-insert-barrier` 现在递归进入 `scf.for`。进入循环前若有 pending
   async 组先插一道 barrier；循环体用一个全新的 pending 状态分析；若体尾仍有
   pending，则在 body 终止符前插一道——它在每次迭代末尾都执行，同时覆盖下一次
   迭代和循环出口。body 内部的 DMA/CT/CPU 规则与直线代码完全一致。
5. 编译：最终 `mlir-opt` 增加 `--convert-scf-to-cf` 与 `--convert-cf-to-llvm`，
   `scf.for` 落成 `llvm.br`/`cond_br`/phi。没有循环时两个 pass 是 no-op。
6. 测试：`test_dynamic_loop_runs_its_run_time_trip_count`（同一编译产物跑
   0/1/4/8 次，核对逐次累加，并断言 MLIR 只有 **一个** `xta.loop`）；
   `test_dynamic_loop_bound_may_be_a_ceildiv`（`ceildiv` 上界）；
   `test_dynamic_loop_without_dma_keeps_zero_trip_zero`（无 DMA 的循环体与零次
   迭代）；`test_dynamic_gemm_k_loop`（循环体内跑引擎 GEMM 的 K 累加）；
   `test_buffer_extent_loop_bound_is_rejected`（动态 buffer extent 上界被拒）。

### Phase 4b：动态 extent 作为值、varlen 与部分尾块 —— **已实施（2026-11-26）**

**目标**：`T.serial(rows)`、`cu_seqlens` 分段、任意长度尾块。

1. **动态 extent 作为 kernel 值**：每个符号外层维度按 (parameter, axis) 首次出现
   顺序、按名字去重，绑定成**尾部标量 kernel 参数**；adapter 在启动时从调用张量
   形状取同名值追加。`T.serial(rows)`、`T.serial(T.ceildiv(rows, 64))`、
   `if rows > 1:` 与 `A[m - 1]` 都可用于同一编译产物。
2. **`xta.copy_1d`（运行期 count 的连续搬运）**：`src`/`dst` + 起始元素偏移 +
   i32 SSA count，lowering 走 `tx81.rdma1d`/`wdma1d`/`memcpy`。调用方传
   `min(tile, remaining)`，尾块只搬有效元素。count 不是编译期常量时，barrier
   pass 把它当作保守的 gap（下一个数据 op 前插 barrier），因为重叠范围无法静态
   证明。
3. **`xta.load_scalar`（CPU 读一个整数元素）**：把 `cu[i]` 这样的运行期值加载成
   i64，可作循环上界、条件与地址项。`shared` 源在 load 前发 `spm_invalidate`
   （K28）；global 源是普通 DDR 读（host 写入的输入天然可见；若段表由引擎在同一
   kernel 内写 DDR，仍需显式 drain，属已知限制）。
4. **前端**：`TX.copy_1d(src, dst, count)`（`tilelang.tsingmicro.language`）；
   `cu[i]` 直接作为 `T.serial(...)`、下标或 count 表达式使用。`tirx.Bind` 标量
   （`rem = T.min(...)`）按绑定值内联解析。
5. **测试**：`test_dynamic_extent_bounds_a_run_time_loop`、
   `test_dynamic_extent_bounds_a_ceildiv_loop`、
   `test_dynamic_extent_in_a_uniform_condition`；
   `test_dynamic_tail_copy_moves_only_live_elements`（n=1/64/100/192 的非整块尾）；
   `test_varlen_segments_read_their_boundaries`（0/1/3/4 段，含空段）；
   `test_scalar_load_bounds_a_loop_and_an_offset`。

**仍未做**：

- `T.Pipelined` 的 `num_stages >= 2` 在动态上界下按普通串行循环处理，暂不做槽位
  轮转（静态上界仍走原流水线）。
- 动态循环不套用 K85 的跨迭代 blocked 累加链：每次 GEMM 自行 prime/drain，结果
  正确但比静态展开慢；K88 的单区域累加仍生效。
- `copy_1d` 只支持连续区间与一个 SPM 侧；stride 化的部分尾块仍不覆盖。
- varlen 的段表若由引擎写 DDR、CPU 随后读，缺少显式 drain。

## 5. 已有可复用的部分

不是从零开始，以下几处已经支持符号量：

- `emit/emitter.py::_linear_index` 已把 `tirx.Var` 映射成 `(handle, 1)` 的线性项，
  `builder.index_linear(constant, terms)` 能把它落成 `arith.muli/addi`。也就是说
  **"标量 × 步长 + 常量"这类地址计算已经能表达**，缺的只是标量从哪来。
- `_bind_params` 已经会为 `PrimFunc` 中非 buffer 的参数发出 `scalar_param`。
- `runtime.TxdaModule.launch` 的 Python 侧已按 64 位槽位打包任意 `int`。
- `T.dynamic(name, dtype)`（`tilelang/language/symbolics.py`）已经是前端公开 API。
- `XtaDialect` 的绝大多数 verifier 只校验 dtype/形状一致性，不校验"静态"；
  静态要求集中在 `XtaSpmAllocate` 与 kernel-parameter 检查两处。

## 6. 风险与待决

| 风险 | 说明 |
| --- | --- |
| ABI 变更的兼容性 | Phase 1 放宽参数类型后，老 kernel 的 `args` 布局不变（仍按槽位），但需要确认 Kuiper 对"槽位里是值而非指针"没有额外要求 |
| DDR buffer 动态维度的指针算术 | 行 stride 来自静态内层维度，起点是 program id + 常量，二者都不读动态 extent；已用 f32 随机数据在设备上验证。符号 extent 只允许一个且在 axis 0，因此 `(m, n, 64)` 这类多个动态外维**不支持** |
| 调用方张量布局 | 动态外层维度仍按行主序、单位最内 stride 解释，调用方必须传连续张量；非连续 view 会读错行 |
| 动态 extent 现在是 kernel 值 | 每个符号外层维度都是尾部标量参数，因此 `T.serial(m)`、`if m > ...` 与 `A[m - 1]` 都能用；代价是这类 kernel 的 ABI 多一个槽位，自适应层与 emitter 必须按相同顺序（按名字去重）列出 |
| 边界 tile | 连续的部分尾块已用 `TX.copy_1d(min(tile, remaining))` 覆盖（n=1/64/100/192 设备验证）；stride 化的部分尾块仍要求按 tile 对齐 |
| 缓存键 | `KernelCache._generate_key` 取的是 `PrimFunc.script(show_meta=True)` 的 SHA256（`tilelang/cache/kernel_cache.py:274`），**不是**传入的 shape。动态 shape 的收益正来自这一点：同一份符号化 PrimFunc 只编译一次。风险反过来了——上游若按 shape 生成不同常量（如 tile 尺寸），就会重新落进按形状分叉；需要保证符号化后 PrimFunc 文本与 shape 无关 |
| varlen 与 K28 | 段边界经 `xta.load_scalar` 读取：shared 源会先 `spm_invalidate`；global 源是普通 DDR 读，host 写入的输入天然可见。若段表由引擎在同一 kernel 内写 DDR，仍需显式 drain |
| 流水线展开 | 动态上界下 `num_stages>=2` 的槽轮转假设静态展开次数 |
| 测试成本 | 动态 shape 的回归要覆盖"同一编译产物跑多个尺寸"，现有 suite 全是静态 |

## 7. 探针

`dev_dbg/tileops_tsm/probe_dynamic_shape.py`：五个最小 kernel，分别触发 L1–L4 的
边界，输出当前的首条错误。

```bash
source tsm_env_setup.sh
export PYTHONPATH=$PWD:$PYTHONPATH
python3 dev_dbg/tileops_tsm/probe_dynamic_shape.py
```

2026-11-26（Phase 4a 之后）的实测输出：

```text
dynamic-buffer: compiled
dynamic-grid: ValueError: the txda backend cannot resolve launch-grid extent blocks: no buffer parameter has a shape named 'blocks'. ...
dynamic-buffer-and-grid: compiled
scalar-index: compiled
scalar-loop: compiled
```

运行期循环的独立探针是 `dev_dbg/tileops_tsm/probe_dynamic_loop.py`：它打印发射出的
`xta.loop`（断言只有一个），并在有设备时按 steps=0/1/4/8 逐个核对累加结果。

Phase 4b 的探针是 `dev_dbg/tileops_tsm/probe_tail_varlen.py`：`tail` 在
n=64/100/192（含非整块尾）上与 `x * 2` 逐元素一致；`varlen` 用
`cu=[0,10,74,74,130]` 跑 0/1/3/4 段，空段被跳过。

## 8. 建议顺序与收益

| 阶段 | 状态 | 解锁 |
| --- | --- | --- |
| Phase 0 | 已完成（2026-11-25） | 消除静默错误（无功能收益，但必要） |
| Phase 1 | 已完成（2026-11-26） | 运行期标量（所有后续阶段的地基） |
| Phase 2 | 已完成（2026-11-26） | 动态 grid：可按 `M`/`N` 分块而不重编 |
| Phase 3 | 已完成（2026-11-26） | 动态 DDR 外层维度；TileOPs 不再按形状逐个编译 |
| Phase 4a | 已完成（2026-11-26） | 运行期串行循环 `xta.loop`（`T.serial(steps)`、`ceildiv` 上界） |
| Phase 4b | 已完成（2026-11-26） | 动态 extent 作为值、运行期 count 的部分尾块、varlen 段边界 |

Phase 3 是收益拐点：它让"形状由输入决定"的算子族（elementwise/norm/reduce/conv）
只编译一次，而不是每个 shape 一个 kernel。

## 9. 参考

- [`tsm_mlir_tx81_backend.md`](tsm_mlir_tx81_backend.md)：后端总体设计
- [`tsm_mlir_tx81_pipeline.md`](tsm_mlir_tx81_pipeline.md) §4：流水线对"保留循环结构"的 P0 依赖
- [`tsm_mlir_tx81_barrier_sync.md`](tsm_mlir_tx81_barrier_sync.md)：K28（CPU/引擎不 coherent）
- [`tsm_mlir_tx81_progress.md`](tsm_mlir_tx81_progress.md)：K20（动态形状被拒）、K21（循环）、K55（grid）
- [`tsm_mlir_tx81_spm_allocator.md`](tsm_mlir_tx81_spm_allocator.md)：SPM 分配的编译期算术
