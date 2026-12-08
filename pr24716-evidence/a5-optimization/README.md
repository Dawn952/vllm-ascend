# A5 Rank8 O-projection optimization evidence

The files in this directory describe an experimental build using a separately initialized SHMEM transport. Use the measurements below to evaluate its performance and the production PR's existing reports to evaluate its current build.

## Single-operator comparison

- Binary SHA-256: `03781e593eab05f97b28b584d0d3cd29183b091fec1a80553f59503a29fbd547`.
- A5 Rank8, CANN 9.3.0.P257, BF16, 32 AIC / 64 AIV for the MIX kernel. Each point uses 12 interleaved groups after ACLGraph warmup, with 72 retained device invocations. The arms are full MM + RS, CANN `MatmulReduceScatterV2` (`comm_mode="ai_cpu"`), and the experimental MIX.
- Each denominator uses the lower mean latency of the two reference paths at that shape. The full route uses `CCU_SCHED` and records the observed RS engine in the CSV. The experimental large-M path uses UDMA Mesh + CLOS.
- All 906 shapes meet 1.20× in the mean, device P95 and all 12 paired groups. Decode covers every logical M from 1 to 768. The 138 Prefill and tail points extend to M=65,800.
- The largest mean speedup, at logical M=474 (physical M=480), includes one unusually slow group in the full MM + RS arm. The mean speedup is 2.777× across all 12 groups and 1.648× when the same group is omitted from both arms. The files retain all 12 groups in the reported aggregates.
- Separate same-host replay-order probes of the early-padding build recorded 1.198× at M=65,531 and 1.195× at M=65,534 with zero gap in one ordering. The two extra shapes are outside the 906-point suite. The diagnostic run also records 2 ms and 20 ms arm intervals outside the timed device window.

[906-point data](rank8-906-point.csv) · [Speedup](rank8-speedup.png) · [Small Decode](rank8-small-decode.png) · [Large Decode](rank8-large-decode.png) · [Prefill](rank8-prefill.png) · [Replay-order data](prefill-tail-order.csv)

## Model-layer comparison

A reduced-expert, eight-layer Kimi K3.1 fixture ran the experimental binary listed above. Each point has 12 paired performance runs and 12 paired profiling runs. The metric is mean device time per O-projection layer on rank 0, including output copies and any actual TensorMove in the full MM + RS path. Route capture records confirm eight fused layers on all eight ranks. The charts show per-layer device latency.

- SP8 and LocalTP8 Decode each cover physical M=32–768 in steps of 32. All 48 points reach 1.20× against full MM + RS, and 27 reach 1.40×.
- SP8 Prefill covers 51 logical M around 4096–16384 using both aligned and short-tail cases. 50 of the 51 points reach 1.40× against full MM + RS.
- LocalTP8 Decode M=384: 66.07 → 46.77 µs/layer (1.413×). SP8 at the same M: 65.41 → 45.24 µs/layer (1.446×).

[99-point data](model-99-point.csv) · [LocalTP8 Decode](model-localtp8-decode.png) · [SP8 Decode](model-sp8-decode.png) · [SP8 Prefill](model-sp8-prefill.png) · [Large Decode sensitivity](decode-variant-deltas.png) · [Variant data](decode-variant-deltas.csv)

## Source snapshot and second standalone run

[Experimental kernel source](experimental-kernel/) contains the three operator sources for the model and standalone campaign identified above. The experimental compiler included the public SHMEM source at revision `f196a88` with A5 UDMA and multi-instance support enabled. The test process provided symmetric source and inbox addresses before graph capture. The in-tree extension uses the existing HCCL/ACL IPC workspace and its build remains independently testable.

The early-padding follow-up binary `f7d07b62e8437002a8b080da45da27e312753de8fa6455d5dfa174268e86a4a1` also reached 1.20× in the mean, P95, and every paired group across [all 906 points](rank8-early-padding-906-point.csv). Its minimum mean speedup was 1.215×. The replay-order data above report the separate fine-tail experiment.

## Production IPC A/B

The production IPC update retains the HCCL/ACL IPC setup and adds a packed Direct-UB branch for small Rank8 Decode, plus in-kernel bounds and zero padding for non-divisible Rank8 Prefill. [Same-host A/B](ipc-same-host-ab.csv) compares device durations from 12 profiled groups per binary and shape. The control is PR commit `2e2be67`. The production branch containing the optimization is commit `a3dbbfb`. The candidate A/B and final build contain identical device binary sections. The final build also passed all three Rank2/4/8 ACLGraph nightly cases. [Small Decode curve](ipc-small-decode-ab.png)

### Production full-shape and model replay

The final Direct-UB IPC binary `7549709efb5f1e832886dd6ba6d4e929db502ce41d00b2c20a477c8edf52683b` completed all 906 Rank8 single-operator cases. Against the faster of the two baselines, 562 points reach 1.20× by mean, 607 by P95 and 489 in all 12 groups. All 906 mean latencies beat the CANN arm. The test retains weaker points against the full baseline. [Device CSV](ipc-rank8-906-point.csv) · [Small Decode](ipc-rank8-small-decode.png) · [Large Decode](ipc-rank8-large-decode.png) · [Prefill](ipc-rank8-prefill.png)

The separate production model replay covers 48 Decode and 51 SP8 Prefill points with 12 timing pairs and 12 profiling pairs. All eight layers fused on all eight ranks. LocalTP8 M=384 reaches 1.053× and SP8 M=384 reaches 1.051× against full MM + RS. SP8 M=16,384 reaches 1.392×. [Model CSV](ipc-model-99-point.csv) · [LocalTP8 Decode](ipc-model-localtp8-decode.png) · [SP8 Decode](ipc-model-sp8-decode.png) · [SP8 Prefill](ipc-model-sp8-prefill.png)
