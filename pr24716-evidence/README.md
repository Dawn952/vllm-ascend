# PR #24716 benchmark and validation evidence

The comparisons cover Ascend 950 A5 and the BF16 Kimi K3 output projection. Dataset revisions are vLLM Ascend commits. A negative latency delta means the fused path took less time.

| Evidence | Tested revision | Contents |
| --- | --- | --- |
| [Operator sweeps](https://github.com/Dawn952/vllm-ascend/tree/cdd513a8fd8dce5c4f6e644e4b1abc1d24779816) | `ddca2fe` | Raw CSV and plots for Rank2, Rank4 and Rank8. Each point has 12 timed ACLGraph groups with 72 retained device invocations. CSVs include logical M, physical M, the observed communication engine, mean, P50, P95 and relative RMS. |
| [Model summary](model-projection-summary.csv) and [paired groups](model-paired-groups.csv) | `818ab75` | Eight-layer fixture with reduced expert count. SP8 Decode, LocalTP8 Decode and SP8 eager Prefill with eight concurrent prompts. Every point has 12 paired timed groups and 12 paired profiling groups. O projection is in µs/layer, including output copies where present. Unprofiled whole-forward latency is in ms/forward and uses the longest device duration across the eight ranks for each sample. |
| [Head model coverage](head-model-coverage.csv) and [per-rank routes](head-model-rank-routes.csv) | `5f9752e` | SP8 and LocalTP8 Decode at M=32/128/384, SP8 eager Prefill at 16,384/16,385. Counts are for all eight O projection layers. The route CSV includes the actual per-layer M and NPU layout IDs, where 0 means NCHW and 2 means ND. |
| [Uneven LocalTP8 replay](head-localtp8-uneven-graph-replay.csv) | `5f9752e` | Rank-local token counts 36–48 use the same 48-row graph bucket per rank in both arms. |
| [Workspace allocation](workspace-allocations.csv) | `818ab75` and `5f9752e` | Direct ACL allocation counts, requested bytes and observed HBM differences from the actual eight-layer model load. Values are per rank. |
| [Weight-layout sweep](prepacked-weights.csv) and [device tasks](prepacked-weights-trace-tasks.json) | `818ab75` | ND `[N,K]`, NZ `[N,K]` and NZ `[K,N]`, with 12 interleaved timing groups. Task counts separate one-time preparation from graph replay. |
| [Mixed serving routes](mixed-sp8-rank-routes.csv) and [device profile extract](mixed-sp8-device-profile.csv) | `5f9752e` | Ten real API Prefill injections and Decode recoveries per arm, each on eight ranks, with the first cycle joined to CANN device tracing. The count of BF16 ReduceScatter tasks matches the shape and includes other model collectives of that shape. |
| [Fixed-schedule token check](mixed-sp8-fixed-correctness.csv) and [mixed-step tokens](mixed-sp8-equal-history-tokens.csv) | `5f9752e` | Token equality between full MM+RS and MIX, repeat-MM+RS control, and private-vs-shared workspace control. Token contents and request text are omitted. |

The per-layer charts are [SP8 Decode](decode-sp8.png), [LocalTP8 Decode](decode-localtp8.png) and [SP8 Prefill](prefill-sp8.png). LocalTP's input AllToAll is outside the O projection timing.

## Current-head checks

Run from the repository on one A5 host exposing eight devices with the extension built:

```bash
python -m pytest -sv -p no:cacheprovider tests/e2e/nightly/single_node/ops/test_kimi_mm_reducescatter.py
```

The command passed all three Rank2/4/8 cases in 56.69 s with CANN 9.3.0. The CPU Kimi wiring and SFA regression run passed 71 tests. The ordered NPU run covers three weight layouts, changed-input ACLGraph replay, the caller-owned prefix and untouched suffix, unsupported input rejection, and separately keyed ordered sequences and communicators. A separate bare-operator Rank4 stress case that ran graphs on different streams without ordering reached device synchronization on all ranks and timed out.

The mixed-model probes used the eight-layer, reduced-expert fixture at DP1/TP8 with DSpark3, chunked Prefill and 12 background Decode requests during each measured injection. Both arms issued 10 injections. The first chunk used M=768 and the subsequent pure Decode replay reused the M=384 graph. The separate fixed-schedule check repeated three injections. All 70 mixed-step tokens with equal history matched, and the 3 injected request outputs matched. Two background requests first differed on FULL Decode steps 32 and 76. Both differences reproduced with per-layer private scratch. A LocalTP8 launch without KV transfer was rejected because graph-only fine-grained TP requires a PD Decode node. A separate `kv_both` launch was rejected because the recompute scheduler requires `kv_consumer`.
