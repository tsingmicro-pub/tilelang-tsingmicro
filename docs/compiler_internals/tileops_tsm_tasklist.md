# tileops_tsm op 支持任务列表

`tileops_tsm` 是 [TileOPs](https://github.com/tile-ai/TileOPs) 的 TX81 特化实现:它通过
`tileops.backend.register_kernel_builder` 把每个 manifest op 的 TX81 kernel 注册成
`target="tsm"`,op 在 txda 张量上调用时自动选中。支持矩阵由 builder 注册表与
manifest 求差得到(`tileops_tsm.support.matrix()`),因此本表与代码不会漂移。

Last updated: 2026-11-30.

## 1. 快照

| 指标 | 数量 |
| --- | --- |
| manifest 中 `implemented` 的 op | 206 |
| 已服务(`supported`) | 124 |
| 被拒(`refused`) | 82 |

按 family(已服务 / 总数):

| family | 已服务 / 总数 | 备注 |
| --- | --- | --- |
| elementwise | 61 / 69 | 比较/select/where/masked_fill 已通;余 0-dim 标量广播等 |
| reduction | 16 / 19 | argmax/argmin(带 index)与 cumprod 缺原语 |
| pool | 13 / 13 | 完成 |
| norm | 10 / 12 | |
| quantization | 6 / 10 | |
| rope | 5 / 5 | 完成 |
| convolution | 3 / 3 | 完成 |
| gemm | 2 / 8 | 分组/int8 GEMM 未接 |
| mamba | 2 / 10 | |
| **attention** | **4 / 22** | GQADense、GQADenseWithLSE、GQAVarlen(单段/多段)、MergeAttentionStates |
| sampling | 0 / 6 | |
| **moe** | **2 / 12** | FusedTopKFwdOp、MoEPermuteAlignFwdOp |
| linear_attention | 0 / 10 | |
| sequence_modeling | 0 / 5 | |
| fft | 0 / 1 | |
| transform | 0 / 1 | |

## 2. Attention(当前主线)

已服务的切片见 `tileops_tsm/kernels/attention.py` 与
`testing/tileops_tsm/test_tileops_tsm_attention.py`。

- [x] **GQADenseFwdOp / GQADenseWithLSEFwdOp**:flash 式 dense GQA,BSHD,
  f16/bf16,D ∈ {64,128,256},causal 或 full,可选 softcap,可选 LSE。
  服务范围:**单个 query block(S_q ≤ 64,含 decode S_q=1/4/8)** 且 KV
  block 数 ≤ 512(S_kv ≤ 32768);causal mask 由每行 "最后可见 key" 表驱动,
  KV 循环按编译期块数展开。
  - 回归:11 个设备用例(README 中的 manifest 语义逐项对照),另有 refusal
    用例覆盖多 query block、超长 KV、RoPE/window。
- [x] **多 query block(S_q > 64)**:已修复(2026-11-27)。根因在 SPM 分配器:
  它在 `xta.loop` 阶段运行,原 liveness 按直线代码计算,循环内使用的 buffer
  可能在回边被另一个 buffer 复用(实测 `last` 的前 32 个 f32 被覆盖,表现为
  第二块 key 的概率质量从 LSE 里消失)。修复:`XtaSpmAllocate` 对 `xta.loop`
  区域把其中引用的 buffer 存活期扩到整个循环;同时 attention 改为**两遍法**
  (pass 1 只求 row max,pass 2 固定 max 求 exp/累加),循环内不再有被 CPU
  反复读取的改写行状态。验证:受控 score(第 j 个 key 的 score = j)下 LSE
  与解析值逐行一致;`S_q=128/192`、2–3 个 KV block、D 64/128、f16/bf16 的
  设备用例全部通过。
  - 性能余项:两遍法把 QK^T 算了两遍。后续可回到单遍 online rescale(分配器
    已修复),或 pass 1 只读 K 的共用优化。
- [x] **GQAVarlenFwdOp(单段 + 多段)**:已服务(2026-11-27)。
  - 单段时 `cu_seqlens=[0,T]`,边界就是张量长度,直接复用 dense 打包布局。
  - 多段:host 侧读 `cu_seqlens`,把每个段的 query tile 各自展开成一次
    dense 调用(段内行连续),逐段比对写回;每段的 causal/full 掩码用
    **逐行 lo/hi 两列边界**在 lane 内比较,不需要运行期标量。
  - 验证:`test_gqa_varlen_one_packed_segment`(3 组)与
    `test_gqa_varlen_multiple_packed_segments`(两段等长 causal、三段不等长
    causal、两段不等长 full),逐段与参考比对。
- [x] **GQA 滑窗与 sinks**:已服务(2026-11-27)。
  - 滑窗:`window_size_left/right` 收窄每行可见区间。边界表按
    **(KV block, query row)** 存储且**相对块起点**,循环内每轮 DMA 一个
    tile,因此 lane 比较不需要循环变量算术。
  - sinks:每 head 一个额外 logit;行 max 以 sink 为初值,pass 2 的 `l` 显式
    加上 `exp(sink - m)`,所以 `sink=-inf` 与无 sink 逐位一致。
  - 验证:`test_gqa_dense_sliding_window`(causal 左窗、双侧窗、仅右窗)与
    `test_gqa_dense_sinks_add_an_extra_logit`;attention 套件 23 项。
- [x] **GQA 融合 RoPE**:已服务(2026-11-27)。
  - `pos_encoding_mode="rope"` + `rotary_dim`(缺省为 D)+
    `rope_layout ∈ {neox, interleaved}`;表按 **KV 位置**索引,Q 用尾部
    `S_q` 行(位置 `i + S_kv - S_q`),与 TileOPs 的 `apply_dense_rope` 一致。
  - 旋转必须写在 kernel 体内:helper 用 `T.buffer_store` 会生成 emitter 不支持
    的 `Bind`,因此三处(1 处 Q、2 处 K)各自内联;写 scratch tile 再拷回,
    避免第一段覆盖第二段仍要读的 lane。
  - 验证:`test_gqa_dense_with_rope`(neox 全长/半长、interleaved 全长)对照
    TileOPs 官方参考;`test_gqa_dense_rope_only_rotates_the_first_channels`
    锁定 `rotary_dim < D` 时尾部通道不变。
- [ ] GQA 变体余项:FP8(`q_scale/k_scale/v_scale`)。

## 3. MoE(第二主线,FusedTopK 已接,其余未接)

MoE 的共同前置是三类原语,建议先补齐再逐 op:

- [x] **运行期索引 gather/scatter**(2026-11-30 实测确认已具备):`T.copy` 的
  region 偏移可以是一个运行期标量 —— 索引表元素经 `xta.load_scalar` 在 CPU 上
  读成 i64,再进入 `index_linear` 做地址算术。已验证的形态:元素级
  gather(`o[i] = s[idx[i]]`)、元素级 scatter(`o[idx[i]] = s[i]`)、行
  gather/scatter、嵌套间接(`s[tbl[idx[i]]]`)、运行期循环(`xta.loop`)内的
  行 gather、SPM 索引表(DMA 落地后 CPU 读,barrier 会 drain)、以及
  `copy_1d` 的运行期行宽。回归:
  `test_runtime_index_{gathers,scatters}_rows`、
  `test_runtime_index_gather_under_a_runtime_count`、
  `test_runtime_index_table_staged_to_spm`。
  - 边界:**元素级**表达式里的运行期索引(`out[i,j] = src[idx[i],j]`)仍不支持,
    走 `T.copy` 的行/元素搬运即可覆盖 permute 的需求。
  - 边界:K28 仍禁止 CPU 标量写回(counter 式的 `slot[eid] += 1` 不能直接写),
    但用一个 SPM ramp tile 取源、以运行期偏移写目标的一次性 copy 可以替代标量写。
- [ ] **带 index 的归约(argmax/top-k)**:CRT 有 `__ArgMax/__ArgMin`,但没有
  op 携带 index,`FusedTopKFwdOp`/`TopKSelectFwdOp` 都需要。
  - 部分基础已就绪:`T.reduce(max)` + 相等掩码 + `T.cumsum` + 加权 `T.reduce(sum)`
    可以选出最低 index(设备验证过 argmax 正确)。
  - [x] `T.serial` 内嵌 `T.Parallel` 已支持(2026-11-30),top-k 的"k 次扫描、
    每次写一列"因此可表达。原因:`_affine_terms` 是静态方法、看不到展开后的
    serial 常量,现在折入 `_loop_consts`。验证用例
    `test_parallel_nest_inside_a_serial_loop`。
  - [x] `if_then_else` 的广播谓词 operand 已支持(2026-11-30)。此前失败不是
    select 本身,而是谓词里的 per-row 标量来自**内核参数(DDR)**:发射器把它
    原样交给 `xta.elementwise`,而 lowering 要求所有输入是 SPM
    (`elementwise inputs must be SPM buffers`,`broadcast = 1` 即 outer)。
    现在 `_eval_operand` 对非 SPM 的 buffer 操作数先 `T.copy` 进 SPM 再用,
    广播类别不变。验证用例
    `test_elementwise_select_predicate_from_parameter` 与
    `test_elementwise_outer_broadcast_from_parameter`。
  - [x] serial 循环变量出现在**复合索引**里也能折入(`g * 16 + j`):`_loop_position`
    现在把折叠后等于 `1 * loop_var`(常量 0)的索引认作该循环轴。验证:分组路由
    的逐组 gather。
  - [x] 全秩 buffer 上**用常量 pin 住一个轴**的 load(`kept[i, g]`)走 affine
    gather,常量成为偏移、未寻址轴 stride=0 广播。验证:同上。
  - [ ] 仍缺:运行期 **SSA 标量**(非 buffer,如 `load_scalar` 结果)作为
    elementwise 操作数;当前只支持常量标量与 SPM 缓冲区的标量广播。
- [ ] **分段/分组 GEMM**:每组 expert 的 tile 范围运行期才知道。

逐 op:

- [x] `FusedTopKFwdOp`:已服务(2026-11-30,分组路由同日补齐)。sigmoid/softmax
  scoring、`top_k`、`renormalize`、`routed_scaling_factor`、可选
  `correction_bias`、分组路由(`num_expert_group > 1` / `topk_group`);logits
  支持 f16/bf16/f32(统一加宽到 f32 计分)。实现:`tileops_tsm/kernels/moe.py`,
  每个 tile 一次 staging,然后 `top_k` 次"row max + 相等掩码 + cumsum 取首个 +
  加权 sum 出 id/权重",最后把选中 lane 掩成 `-inf`;并列取较小 index。分组时
  先逐组 reduce 出组分数(有 bias 取组内 top-2 之和,否则取最大值),再用同一套
  max/mask/cumsum 扫描保留 `topk_group` 个组,展开成专家掩码后照常选专家。行数
  对齐到 row block(单 token / 素数 token 也服务)。验证:
  `testing/tileops_tsm/test_tileops_tsm_moe.py` 16 个服务用例(两种 scoring、
  renorm、bias、scaling、分组 8/4 与 4/2、4/3、E 非 32 倍数、T=1、T=9、T=129、
  f16/bf16)+ 1 个拒绝用例,另在 `dev_dbg/tileops_tsm/probe_fused_topk.py` 逐项
  对照 TileOPs 参考。官方 workload 验证器
  (`python -m tileops_tsm.runner --op FusedTopKFwdOp`)**17 pass / 0 fail /
  0 refused**,覆盖 T=1/32/512/4096、E=128/256/384、f16/f32/bf16、
  correction_bias、renormalize、routed_scaling_factor 与 DeepSeek-V3 分组。
- [x] `MoEPermuteAlignFwdOp`:已服务(2026-12-01),`T*K <= 4096` 单 tile,
  更大 shape 多 tile 并行。两遍路由块循环 —— 第一遍 one-hot+cumsum 累加每 expert
  直方图;求出 pad 偏移(`ceil(cnt/BS)*BS`,BS 为 2 的幂)后,第二遍用块内 cumsum
  排名 + 前块计数得到全局排名,每条路由经一次 count-1 `copy_region` 写回预填好的
  输出;`expert_ids` 按 expert 的块范围逐块写。
  - 超过 4096 路由走三次 launch 的多 tile 分工(设备无跨 tile barrier):
    `hist`(grid=tiles,每块直方图自己的连续 route chunk)→ `offset`(单块求和、
    求 pad 偏移与每 tile 的 exclusive 前缀 `BEF[tile, expert]`)→ `scatter`
    (grid=tiles,块内排名 + `BEF` 得全局排名;每块还写自己那段连续 expert 的
    `expert_ids`)。tile 数取 `<numel, experts, 16>` 的最大公因子,保证 route chunk
    与 expert 段都整除、无需运行期分支;单 tile 路由数仍受 4096 watchdog 上限
    约束,故全局上限 16×4096。
  - 安全配方见 `docs/compiler_internals/tsm_device_hazards.md`(无 `T.fill`/
    无 `copy_1d`)。route ramp 由 host 传入 `arange`,每块只把本 chunk 落 SPM:
    在 `T.Parallel` 里构造 `numel` 长度的 ramp 会被降成 fill+cumsum 的 f32 影子
    (约 3×numel×4 字节),超出 SPM。
  - 拒绝码:`op.watchdog`(每 tile 超过 4096 路由)、`shape.tiles`(routes 与
    experts 在 [2,16] 内无公因子)、`param.block_size`(非 2 的幂)。
  - 验证:`test_moe_permute_align` 10 个设备用例(T=32/E=32/BS=8、T=1/32/512
    ×E=128/256/384、T=513/E=4 走非 16 tile、T=4096×E=128/256/384 走多 tile)
    - 3 个拒绝用例,与 `dev_dbg/tileops_tsm/probe_permute_align_multi.py`,均逐
    元素对照 `workloads.moe.ref_permute_align`。官方 workload 验证器
    (`python -m tileops_tsm.runner --op MoEPermuteAlignFwdOp`)**12 pass / 0 fail
    / 0 refused**,含 T=4096 的 E=128/256/384。
- [ ] `MoEPrePermuteFwdOp` / `MoEPostPermuteFwdOp`:
  token→expert 排序、对齐填充、反向还原。
- [ ] `MoEGroupedGEMMFwdOp` / `MoEGroupedGEMMFP8FwdOp`:按 expert 分组 GEMM。
- [ ] `MoEExpertMLPFwdOp` / `IndexedExpertMLPFwdOp` / `SharedExpertMLPFwdOp`:
  分组 GEMM + activation(`silu_and_mul`、`swigluoai`)。
- [ ] `FusedMoEFwdOp` / `FusedMoEExpertsFwdOp` / `FusedMoESharedExpertFwdOp`:
  组合以上步骤的融合 kernel。

## 4. 其它 family(按收益排序)

- [ ] `linear_attention`:DeltaNet / GLA / KDA / GDN(分段递推,依赖
  `xta.loop` + 段边界标量;状态写回 DDR)。
- [ ] `mamba`:chunk 扫描与状态更新。
- [ ] `sampling`:top-k/top-p mask、随机源(CRT `randgen.c` 未接)。
- [ ] `gemm`:`GroupedGEMMFwdOp`、`GEMMINT8W8A8FwdOp`(与 MoE 分组 GEMM 同源)。
- [ ] `reduction`:`Argmax/Argmin`、`Cumprod`。
- [ ] `sequence_modeling` / `fft` / `transform`:按需接入。

## 5. 维护约定

- 本表每完成一项就把 `- [ ]` 改为 `- [x]`,并写一行"怎么验证的"(用例名或
  probe),不写计划性描述。
- 新增 builder 后先跑 `tileops_tsm.support.matrix()` 确认矩阵里出现该 op;
  若只服务部分 shape,在 builder 里按能力 `refuse(op, code, reason)`,矩阵仍
  显示 supported,拒绝码出现在调用侧。
- 这里的每一项都必须有设备回归(`testing/tileops_tsm/`)或
  `dev_dbg/tileops_tsm/` 探针;没有验证记录的项保持未勾选。
