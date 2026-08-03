# MLOps Assignment Report

## Phase 1: Serving Configuration

- **model**: Qwen/Qwen3-30B-A3B-Instruct-2507. As requested.
- **max-model-len**: 8192. 8k is lower context than model's native max, but more than enough for the task. a prompt is at most ~3k tokens (question ~100, schema ~1500, extra text ~100). Capping context keeps KV cache slots smaller, leaving more GPU memory for concurrent sequences.
- **gpu-memory-utilization**: 0.9. Safe ceiling that leaves 10% for CUDA kernels, drivers, and PyTorch processes.
- **dtype**: bfloat16. Native H100 precision, with no accuracy loss vs float32 for inference.
- **max-num-seqs**: 32. Caps concurrent sequences in flight. with 10 RPS with ~2s end-to-end per request, we get ~20 requests overlap at any moment; 32 gives headroom.
- **enable-prefix-caching**: Added in Phase 6. System prompt and schema repeat across requests to the same DB, so prefix caching skips KV recomputation for those tokens, improving throughput.

---

## Phase 5: Baseline Eval

Ran 30 questions from `eval_set.jsonl` against the agent (Qwen3-30B-A3B, MAX_ITERATIONS=3).

| Metric | Value |
|---|---|
| Overall pass rate | 40% (12/30) |
| iter_1 pass rate | 30% (9/30) |
| iter_2 pass rate | 40% (12/30) |
| iter_3 pass rate | 40% (12/30) |
| Loop improvement | +10pp |

The verify→revise loop earns its keep: 3 questions were rescued by the revise step that would have failed at iteration 1. 
All recoverable cases were fixed in the first revision — the loop adds no value beyond iter_2 on this eval set. The remaining 60% failures are due to complex multi-table joins, ambiguous schema column names, and questions requiring domain knowledge the model lacks.

---

## Phase 6: SLO Diagnosis

**SLO target:** P95 agent latency < 5s at 10+ RPS over a 5-minute window.

**Note on test duration:** All load tests were run for 60 seconds rather than the required 300 seconds. This was done because i didn't have more time to iterate across configurations. 
Sustained 300s runs would likely show worse P95/P99 as the vLLM queue builds up over time — the 60s results are optimistic. A proper SLO measurement requires the full 5-minute window.

**Iteration 1 — Baseline load test**
- Saw: 10 RPS → 225/3000 succeeded (7.5%), P95=116s, 1648 timeouts, 863 client errors.
- Hypothesized: 10 agent RPS = 20-30 vLLM RPS (2-3 LLM calls per agent run). The H100 saturated, queue backed up, requests timed out at 120s.
- Changed: Dropped to 2 RPS to find the sustainable baseline → P95=7.1s, P50=1.15s.

**Iteration 2 — Workers + token cap + SQL timeout fix**
- Saw: Langfuse traces showed `execute` node taking 16s on some queries. Agent returning 500s under load — single uvicorn worker serializing concurrent requests.
- Hypothesized: (a) `sqlite3.connect(timeout=)` only controls lock acquisition, not query runtime — slow SQL runs unchecked. (b) Single worker is the concurrency bottleneck.
- Changed: Added 4 uvicorn workers (`--workers 4`), capped LLM output at `max_tokens=512`, fixed SQLite timeout using `set_progress_handler` to actually interrupt long-running queries.
- Result: At 2 RPS — P99 dropped from 92s → 11.8s, achieved RPS improved from 1.2 → 1.88.

**Iteration 3 — Prefix caching**
- Saw: At 5 RPS, achieved only 2.57 RPS, P95=21s. Requests waiting queue building in Grafana. Prefix cache hit rate was 0%.
- Hypothesized: Same system prompt and DB schema are sent on every request. Without prefix caching, vLLM recomputes the KV cache for those tokens every time — wasted prefill work.
- Changed: Added `--enable-prefix-caching` to the vLLM start script.
- Result: Prefix cache hit rate reached 80%. Achieved RPS at 5 RPS target improved from 2.57 → 3.50 (+36%). Max latency dropped from 85s → 42s.

**Final verdict — SLO not hit**
System sustains ~3.5 agent RPS vs the 10 RPS target. P95 at 5 RPS is 12s vs 5s SLO. Gap: 2.4× in throughput, 2.4× in latency. Root cause: a single H100 with a 30B MoE model sustains ~14 vLLM calls/second; the agent requires 20-30 calls/second at 10 RPS. To close the gap: skip the verify call when execution succeeds without error (reduces LLM calls from 2-3 to 1-2 per request), use speculative decoding to reduce decode latency, or run multiple vLLM replicas behind a load balancer.

**Quality after tuning**

| Config | Pass rate | iter_1 | iter_final | Loop improvement |
|---|---|---|---|---|
| Baseline (MAX_ITERATIONS=3) | 40% | 30% | 40% | +10pp |
| Tuned (MAX_ITERATIONS=2) | 36.7% | 26.7% | 36.7% | +10pp |

Quality regressed -3.3pp from reducing MAX_ITERATIONS from 3 to 2 — one fewer revision attempt means some questions that were rescued at iter_3 now fail. The loop still earns its keep (+10pp) in both configs.

---

## Agent Value

The verify→revise loop added measurable value: iter_1 pass rate was 30%, rising to 40% by iter_3 — a 3-question rescue on 30 questions. Manual testing of 5 questions confirmed the pattern:

| Question | First attempt | Issue |
|---|---|---|
| Financial — male clients | 0 rows | `gender = 'm'` should be `'M'` — case sensitivity |
| Formula_1 — GP coordinates | Correct | — |
| Superhero — Ajax powers | Correct | — |
| Toxicology — carcinogenic % | NULL | Label is `'+'` not `'carcinogenic'` |
| Formula_1 — Hamilton lap time | 3929 seconds | Wrong time format assumption |

2/5 correct on first attempt. The failures are subtle — the SQL ran without error but returned zero rows or nonsense values. This is exactly the case the verify→revise loop is designed to catch: "query ran but result looks wrong." The reviser fixed the case sensitivity failure (Praha, male clients) but couldn't fix label mismatches or format assumptions without schema sample values. The loop is not free — it costs 1-2 extra LLM calls per rescued question and is the primary reason the system can't hit 10 RPS on a single H100. The quality-latency tradeoff is real and measurable.

**Known verifier weaknesses:**
- **Duplicate rows not flagged**: the Australian Grand Prix question returns 11 identical rows (missing DISTINCT) but the verifier marks it ok. The gold SQL uses DISTINCT. This is a false positive — the verifier passes a wrong answer.
- **NULL results accepted**: the "crimes in 1995" question returns NULL (AVG over empty set) after 3 iterations. The verifier correctly flagged it each time, but the reviser couldn't produce a working query — the agent hits MAX_ITERATIONS and returns a wrong answer anyway.
- **SQL timeout fix had limited impact**: we fixed SQLite's `connect(timeout=)` which only controls lock acquisition, not query runtime, using `set_progress_handler`. However the P99 improvement in iteration 2 was primarily from adding uvicorn workers and capping `max_tokens`, not the timeout fix itself.

---

## What I'd Do With More Time

1. **Skip verify step on clean execution**: if SQL ran without error and returned rows, go straight to return. can reduce average LLM calls per request (from ~2.3 to ~1.3) without touching vLLM config.
2. **Smarter verifier**: the current verifier accepts duplicate rows (Australian Grand Prix returns 11 identical rows). Adding a deduplication check in the prompt or post-processing would improve eval accuracy without extra LLM calls.
3. **Eval the verifier separately**: measure what % of the verifier's "ok" decisions are actually wrong (false positives). Right now 60% of questions fail overall — some of those are verifier false positives that send the agent to END with a wrong answer. Quantifying this would tell us whether to invest in a better verifier or a better generator.
4. **Schema-aware generation**: the current schema rendering dumps all tables and columns. Filtering to only the tables relevant to the question (via embedding similarity) would reduce prompt size, cut prefill time, and reduce the model's confusion from irrelevant tables.
