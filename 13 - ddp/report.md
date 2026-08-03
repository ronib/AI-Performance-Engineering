# Scaling LLM Training with PyTorch DDP

**Roni Bar-David**

### 1. Maximum per-device batch size

**Result: 16.** I run single-GPU jobs at power-of-2 batch sizes: 8, 16, 32.
the 8 batch size completed with step of 0.1434 seconds, 16 batch size completed with step time 0.2577 seconds.
The 32 failed at command `logits.float()` with OutOfMemoryError "CUDA out of memory. Tried to allocate 3.07 GiB"
I used different service account than node-sa to pull the image as it was from shared registry. 

### 2. Model verification
`train.py` lines 165–170 uses the GPT-2 Large configuration:
`n_layer=36`, `n_embd=1280`, `n_head=20`, `n_positions=1024`, `vocab_size=50257`.

these logs line appear in 1gpu_log.txt (lines 61-62), and 4gpu_log.txt (lines 253-254).
```
[Comm] Trainable parameters: 774,030,080
[Comm] Theoretical grad payload / step (fp32): 3,096,120,320 bytes
```

this log appear in 4gpu_log.txt (line 255)
```
[Comm] Theoretical ring all-reduce bytes/GPU/step: 4,644,180,480 bytes   (4-GPU run)
```

---

### 3. Loss vs. steps
graph in graphs/loss_vs_steps.png shows 4-GPU curve ends lower and its based on the log files (step 500 and inference block)

| | 1 gpu | 4 gpu  |
|-|-|--------|
| final loss| 7.7| 7.5 |
| final eval_los | 7.0 | 6.8 |

.
Per step the 4-GPU run looks better, but each of its steps covers 4× the data (16 per GPU × 4), so the next graph compares by time

### 4. Loss vs.time
graph in graphs/loss_vs_time.png show that the 1-GPU run reaches loss 7.73 in **176 seconds**.
while the 4-GPU run needs **2512 seconds** (X 14) to reach slightly lower loss (7.49).

data is from log files in train_runtime field


### 5. Training throughput

| Metric | 1-GPU | 4-GPU      |
|---|---|------------|
| `train_runtime` | 176.3 s | 2512 s     |
| `train_samples_per_second` | 45.38 | 12.74      |
| `train_steps_per_second` | 2.836 | 0.199      |
| Avg step time (`[Comm]` log) | 0.2551 s | 4.9864 s |

data from the final Trainer summary line in each log. 
average step time is median of the 50 entries. mean skewed by 10 eval pauses.
4-GPUs deliver less samples/s vs 1 GPU. adding hardware made training 3.6× slower.


### 6. Inference (evaluation) throughput

| Metric | 1-GPU | 4-GPU |
|---|---|---|
| `eval_samples_per_second` | 168.90 | 634.25 |
| `eval_runtime` | 2.9545 s | 0.7868 s |
| `eval_loss` | 7.018 | 6.816 |

data from final inference block at the end of logs. Inference is **3.76× faster** — 94% of ideal linear scaling — on the same four GPUs that
made training slower, because evaluation is forward-only and synchronises no gradients.
eval_loss is not comparable. the 4 gpu run saw X 4 of the data, it's not faster compute. 
### 7. Communication numbers

| Metric | 1-GPU | 4-GPU |
|---|---|---|
| Total measured comm time | 0 s | **2342.01 s** |
| Total measured comm bytes | 0 | **1,548,060,160,000** (1.548 TB) |
| Avg comm time per all-reduce call | 0 s | 0.043058 s |
| Avg comm time per optimizer step | 0 s | **4.684 s** |
| Theoretical grad payload per step (fp32) | 3,096,120,320 B | 3,096,120,320 B |
| Theoretical ring all-reduce bytes/GPU/step | 0 | 4,644,180,480 B |

With ring all-reduce each GPU moves 2(N−1)/N ≈ 1.5× the gradient payload (4.64 GB/step), w
which is the volume behind the measured comm time.
Communication (4.68 s of the 5.02 s step) explains the gap.
ideal compute-only 0.255 s → observed 4.998 s → gap 4.743 s → measured comm 4.684 s → 98.8% explained.
it runs at ~0.99 GB/s because the 1-GPU preset has no InfiniBand, so NCCL falls back to Ethernet.

### 8. Did DDP improve performance?

no for Training (3.6× worse), yes for Inference (3.76×).
the loss-vs-time graph is decisive, at every moment single GPU is ahead.
The gap is entirely communication.

| | Ideal | Achieved | Efficiency |
|---|---|---|---|
| Training | 4.00× | 0.28× | **7%** |
| Inference | 4.00× | 3.76× | **94%** |

Each step all-reduces 4.64 GB/GPU over a ~1 GB/s link, so the GPUs idle ~93% of the time. 
Inference exchanges no gradients, so it scales almost perfectly. thus the network, not DDP, is the bottleneck.

I added extra graph to show it graphs/step_time_breakdown.png


### 9. Options for improvement
1. Faster interconnect (root cause): the same 4.64 GB takes ~8 ms over NVLink or ~186 ms over InfiniBand, vs 4684 ms on Ethernet.
2. Gradient accumulation = 32. Amortizes one all-reduce over 32 micro-batches: 8.16 s compute + 4.68 s comm = 12.84 s for 2048 samples = 160 samples/s vs 62.8 on 1 GPU (2.5×, 64% efficiency). Best software-only fix.
3. Gradient compression (bf16_compress_hook): bf16=True is already set but AMP keeps fp32 master gradients, so the payload stays 3.096 GB. Casting gradients to bf16 halves it to ~2.34 s/step (~1.9×).
4. Activation checkpointing: frees memory to raise the batch above 16, adding compute to hide the fixed comm cost.

