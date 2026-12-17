# The cost of preloading a KV cache

A calculator and a small simulator for the economics of **preloading
knowledge into a language model**: prefill a corpus once, keep the resulting
KV cache, and answer every query from it instead of retrieving chunks and
re-prefilling them each time.

[Run the project](#running-it) · [Code map](#code-map)

The idea is attractive (no retrieval pipeline, no chunking, the model sees
everything) but it trades compute for memory, and memory has a price and a
load latency. This project makes those trade-offs concrete with four pieces:

1. **KV-cache size** from architecture numbers (layers, KV heads, head
   dimension, dtype), with presets that show why GQA and MLA matter.
2. **Prefill time** from a FLOPs model (linear + quadratic attention term)
   on a few GPU presets.
3. **Break-even analysis** for self-hosted storage tiers (GPU HBM, CPU RAM,
   NVMe, object storage) and for provider prompt caching (cache write 1.25x,
   cache read 0.1x, TTL), plus a `usable_context` helper that applies a
   degradation curve (advertised 128K vs ~32K usable on reasoning-heavy
   tasks) and warns when a corpus does not fit.
4. **A month-long simulation** with Poisson arrivals comparing RAG, naive
   preloading and provider prompt caching on dollars and time-to-first-token.

Everything is standard-library Python; the whole report runs in well under a
second.

> All numbers are estimates for capacity planning. GPU peaks, prices, cache
> multipliers and storage prices are presets meant to be overridden; the
> FLOPs and bandwidth models ignore kernel details, batching interactions and
> network effects. Treat the outputs as orders of magnitude, not benchmarks.

## What the numbers say

```text
$ python -m preload kv
KV cache size (BF16)
model                                                     KV/token   4K ctx (GiB)  16K ctx (GiB)  64K ctx (GiB)  128K ctx (GiB)
--------------------------------------------------------  ---------  ------------  -------------  -------------  --------------
Llama-3-8B-style (GQA, 8 KV heads)                        128.0 KiB         0.500           2.00           8.00            16.0
Llama-3-70B-style (GQA, 8 KV heads)                       320.0 KiB          1.25           5.00           20.0            40.0
Llama-2-7B-style (MHA, 32 KV heads)                       512.0 KiB          2.00           8.00           32.0            64.0
DeepSeek-V3-style MLA (latent 512 + 64 rope, 37B active)  68.6 KiB          0.268           1.07           4.29            8.58
```

A 70B-class BF16 model holds **40 GiB of KV cache at 128K tokens**, half an
H100. A 7B model with plain multi-head attention needs more cache than the
70B GQA model. MLA compresses the same context into under 9 GiB.

```text
$ python -m preload prefill
Prefill time estimate (MFU 50%)
model                                gpu               4K (s)  16K (s)  64K (s)  128K (s)  attn share @128K
Llama-3-8B-style (GQA, 8 KV heads)   H100 SXM (80 GB)   0.141    0.672     4.40      13.3  68%
Llama-3-70B-style (GQA, 8 KV heads)  L20 (48 GB)         10.0     44.6    249.1     686.6  55%
Llama-3-70B-style (GQA, 8 KV heads)  A100 (80 GB)        3.85     17.1     95.4     263.0  55%
Llama-3-70B-style (GQA, 8 KV heads)  H100 SXM (80 GB)    1.21     5.39     30.1      83.0  55%
```

(Single GPU, ideal scaling with `--num-gpus`.) Past roughly 100K tokens the
quadratic attention term is more than half of the work, which is why prefill
gets disproportionately expensive at long contexts.

```text
$ python -m preload breakeven            # defaults: 100K-token corpus, 70B model, H100 at $3/h
Self-hosted break-even: cache 32.8 GB, prefill 55.1 s ($0.0459) on H100 SXM (80 GB) @ $3.0/h
tier                $/GB-mo  storage $/mo  load s  saved $/query  break-even q/mo  q/day
------------------  -------  ------------  ------  -------------  ---------------  -----
GPU HBM (resident)     27.4         897.0       0          0.046           19,550  651.7
CPU RAM (pinned)       4.00         131.1    1.31          0.045            2,926   97.5
Local NVMe            0.150          4.92    6.55          0.040            121.6   4.05
Object storage        0.023         0.754    65.6         -0.009            never  never

Provider prompt caching for a 100,000-token corpus
pricing                                       TTL min  plain $  write $  read $  break-even reads/write  min q/hour
--------------------------------------------  -------  -------  -------  ------  ----------------------  ----------
explicit cache, 5 min TTL (1.25x / 0.1x)            5    0.300    0.375   0.030                   0.278        2.94
explicit cache, 1 h TTL (2x / 0.1x)                60    0.300    0.600   0.030                    1.11       0.747
implicit cache, no write premium (1x / 0.5x)       10    0.300    0.300   0.150                       0           0

WARNING: corpus 100,000 tokens exceeds the usable window of 32,768 tokens (131,072 advertised, profile 'reasoning'); expect quality loss or split the corpus (4 shards).
```

Reading the self-hosted table: keeping the cache resident in HBM costs
about USD 900/month of GPU memory, so it only beats recomputation above ~650
queries/day; NVMe is almost free to keep but each query pays 6.5 s to load
33 GB; object storage loads slower than the prefill it replaces, so it never
pays. For provider caching, with a 1.25x write premium and a 0.1x read
discount you need only 0.28 reads per write to come out ahead, which with
Poisson arrivals and a 5-minute TTL means about 3 queries per hour.

```text
$ python -m preload simulate --corpus-tokens 100000 --queries-per-day 200 --gpu h100 --tier nvme
Simulated 30 days: corpus 100,000 tok, 200 q/day, Llama-3-70B-style (GQA, 8 KV heads), 1x H100 SXM (80 GB) @ $3.0/h, seed 0
strategy                                              queries  $/month  $/query  mean TTFT s  p95 TTFT s  hit rate  notes
----------------------------------------------------  -------  -------  -------  -----------  ----------  --------  ---------------------------------------
A  RAG, top-8 x 512 tok (self-hosted)                   5,926     14.7    0.002         1.33        1.33  -         prefill 4,296 tok/query, decode 1.7 s
B  preload, cache in Local NVMe (self-hosted)           5,926     60.5    0.010         6.72        6.72  100%      cache 32.8 GB, load 6.6 s, decode 4.5 s
C  provider explicit cache, 5 min TTL (1.25x / 0.1x)    5,926     1,244    0.210         3.91        7.30  49%       expected hit rate 50% at 8.3 q/h
   provider, no caching (reference)                     5,926     1,808    0.305         7.30        7.30  -
WARNING: corpus 100,000 tokens exceeds the usable window of 32,768 tokens ...
```

Two things the simulation surfaces that the back-of-the-envelope math
hides: naive preloading makes **every decode step slower** (each generated
token reads the whole 33 GB cache, so decode takes 4.5 s instead of 1.7 s),
and at 200 queries/day the 5-minute TTL only hits half the time, so the
provider bill is still two thirds of the uncached one. Raise the volume and
the picture flips:

```text
$ python -m preload simulate --tier hbm --queries-per-day 2000 --num-gpus 2
strategy                                               queries  $/month  $/query  mean TTFT s  p95 TTFT s  hit rate
A  RAG, top-8 x 512 tok (self-hosted)                   60,169    149.5    0.002        0.688       0.688  -
B  preload, cache in GPU HBM (resident) (self-hosted)   60,169    1,132    0.019        0.082       0.082  100%
C  provider explicit cache, 5 min TTL (1.25x / 0.1x)    60,169    2,132    0.035        0.427       0.420  100%
   provider, no caching (reference)                     60,169   18,358    0.305         7.30        7.30  -
```

## Code map

```text
kv-preload-economics/
├── preload/
│   ├── __init__.py        # package marker
│   ├── __main__.py        # `python -m preload`
│   ├── tables.py          # fixed-width table rendering, human-readable byte sizes
│   ├── kvsize.py          # ModelSpec + presets (Llama-3-8B/70B GQA, MHA 7B, DeepSeek-style MLA),
│   │                      #   kv_bytes / kv_gib / kv_table
│   ├── prefill_cost.py    # GPUSpec + presets (L20, A100, H100), prefill_flops (linear + quadratic
│   │                      #   attention), prefill_seconds, prefill_table
│   ├── economics.py       # StorageTier presets and self-hosted break-even; ProviderPricing with
│   │                      #   write/read multipliers, TTL, Poisson break-even rate; usable_context
│   │                      #   degradation profiles and check_corpus warning
│   ├── simulate.py        # SimConfig, Poisson arrivals, strategies A/B/C (+ uncached reference),
│   │                      #   TTFT and $ accounting, simulation_table
│   └── cli.py             # argparse: kv | prefill | breakeven | simulate | report
├── tests/
│   ├── test_kvsize.py     # known sizes (8B = 128 KiB/token, 70B@128K = 40 GiB), ordering, linearity
│   ├── test_prefill.py    # monotonic and superlinear in tokens, GPU ordering, continuation < full
│   ├── test_economics.py  # break-even monotonicity, tier ordering, provider closed forms, warnings
│   └── test_simulate.py   # determinism, hit rate vs closed form, cost trends, CLI smoke test
├── pytest.ini
├── requirements.txt       # pytest only
└── .gitignore
```

How the pieces fit: `kvsize` and `prefill_cost` are pure functions of the
model/GPU presets. `economics` combines them with storage and provider
prices into break-even numbers. `simulate` reuses all three to price each
query of a generated arrival stream. `cli` only parses flags, builds a
`SimConfig` and prints tables.

![The cost of preloading a KV cache · Architecture and data flow](docs/architecture.svg)

## Model details

**KV size.** For $`L`$ layers, $`H`$ KV heads of dimension $`d_h`$ and $`b`$ bytes per
element, keys and values use $`2LHd_hb`$ bytes per token. MLA stores a latent
vector and a rotary component, using $`L(d_{\mathrm{latent}}+d_{\mathrm{rope}})b`$
bytes per token. The 70B preset uses
80 layers, 8 KV heads of dimension 128 in BF16, giving 320 KiB per token.

**Prefill.** For $`T`$ new tokens after a context of length $`C`$, the model adds
$`2PT`$ linear FLOPs to $`4Ld(TC+T^2/2)`$ causal attention FLOPs. Here $`P`$ counts
parameters, $`L`$ counts layers and $`d`$ is the hidden size. Divide the total by
the GPU’s dense BF16 peak times the efficiency factor (default 0.5) and
the number of GPUs (ideal scaling).

**Decode** (simulation only). Memory-bound: each token reads the weights
(amortised over `--decode-batch` concurrent sequences) plus the sequence's
own KV cache, divided by HBM bandwidth. This is what makes preloaded
contexts slower per token.

**Self-hosted break-even.** Divide monthly storage cost by the savings per
query (prefill cost minus load cost). If the savings are zero or negative,
storage cannot pay for itself. Load time is charged as GPU time. HBM's price is the GPU's hourly
price times 730 h divided by its capacity (opportunity cost).

**Provider caching.** Count ordinary input tokens $`I`$, cache reads $`R`$,
cache writes $`W`$ and output tokens $`O`$ separately. With per-token prices
$`p_{\mathrm{in}}`$ and $`p_{\mathrm{out}}`$, the default cache multipliers give

```math
\mathrm{cost}=p_{\mathrm{in}}(I+0.1R+1.25W)+p_{\mathrm{out}}O.
```

With Poisson arrivals at rate $`\lambda`$ and a TTL $`\tau`$ refreshed on
each hit (using matching time units), the expected number of reads
per write is $`\exp(\lambda\tau)-1`$ and the hit rate is $`1-\exp(-\lambda\tau)`$. The
simulation reproduces this within sampling noise (`tests/test_simulate.py`).

**Usable context.** `usable_context(advertised, profile)` multiplies the
advertised window by a per-task fraction (`lookup` 1.0, `summarization`
0.5, `reasoning` 0.25; override with `fraction=`). `check_corpus` returns
a warning with the number of shards needed when the corpus is larger.

## Running it

Python 3.10+, no runtime dependencies.

```bash
pip install -r requirements.txt          # pytest only

python -m preload report                 # every table with defaults
python -m preload kv --contexts 8192 32768 131072
python -m preload prefill --efficiency 0.4 --num-gpus 8
python -m preload breakeven --corpus-tokens 30000 --model llama3-8b --gpu a100 --profile lookup
python -m preload simulate --corpus-tokens 100000 --queries-per-day 200 --gpu h100 --tier nvme
python -m preload simulate --model deepseek-mla --tier ram --queries-per-day 500 --provider explicit-1h
python -m preload simulate --gpu-usd-per-hour 2.2 --decode-batch 16 --seed 3

python -m pytest -q
```

Flags shared by `breakeven`, `simulate` and `report`: `--corpus-tokens`,
`--queries-per-day`, `--days`, `--model {deepseek-mla,llama3-70b,llama3-8b,mha-7b}`,
`--gpu {a100,h100,l20}`, `--gpu-usd-per-hour`, `--num-gpus`,
`--tier {hbm,nvme,object,ram}`, `--provider {explicit-1h,explicit-5m,implicit}`,
`--query-tokens`, `--output-tokens`, `--rag-chunks`, `--chunk-tokens`,
`--efficiency`, `--provider-gpus`, `--decode-batch`, `--advertised-context`, `--profile`, `--seed`.

No API keys are needed; provider prices are plain numbers in
`preload/economics.py` (`PROVIDERS`) that you should replace with your own
price sheet.

## Sample output

```text
$ python -m preload simulate --model deepseek-mla --tier ram --queries-per-day 500 --provider explicit-1h
Simulated 30 days: corpus 100,000 tok, 500 q/day, DeepSeek-V3-style MLA (latent 512 + 64 rope, 37B active), 1x H100 SXM (80 GB) @ $3.0/h, seed 0
strategy                                             queries  $/month  $/query  mean TTFT s  p95 TTFT s  hit rate  notes
---------------------------------------------------  -------  -------  -------  -----------  ----------  --------  --------------------------------------
A  RAG, top-8 x 512 tok (self-hosted)                 15,078     19.2    0.001        0.726       0.726  -         prefill 4,296 tok/query, decode 0.9 s
B  preload, cache in CPU RAM (pinned) (self-hosted)   15,078     51.3    0.003        0.382       0.382  100%      cache 7.0 GB, load 0.3 s, decode 1.5 s
C  provider explicit cache, 1 h TTL (2x / 0.1x)       15,078    529.8    0.035        0.413       0.413  100%      expected hit rate 100% at 20.8 q/h
   provider, no caching (reference)                   15,078    4,600    0.305         4.49        4.49  -
WARNING: corpus 100,000 tokens exceeds the usable window of 32,768 tokens (131,072 advertised, profile 'reasoning'); expect quality loss or split the corpus (4 shards).
```

With a compact MLA cache (7 GB) and CPU RAM as the tier, preloading beats
RAG on latency at a modest cost premium, which is the regime the idea is
designed for.

## Caveats

* Self-hosted dollars assume per-second GPU billing with no idle time. A
  reserved GPU costs the same whether it prefills or waits; the break-even
  tables are about *marginal* compute.
* Provider latency on a cache miss is estimated with the same FLOPs model on
  `--provider-gpus` (default 8) GPUs of the chosen preset; real providers
  differ.
* The degradation profiles are illustrative fractions, not measurements of
  any particular model; set `--profile` or use `usable_context(...,
  fraction=)` with your own evaluation results.

Related open-source projects: [vLLM](https://github.com/vllm-project/vllm)
(prefix caching, KV offloading), [SGLang](https://github.com/sgl-project/sglang)
(RadixAttention prefix reuse) and [LMCache](https://github.com/LMCache/LMCache)
(KV cache storage across tiers).
