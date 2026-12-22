# Small Language Model (SLM) Architecture Lab

This project compares four modern foundation model architectures from scratch using **PyTorch** and **TinyStories** on Kaggle **GPU T4 x2**.

## 1. Experiment Setup
* **Hardware:** Kaggle **GPU T4 x2** (`nn.DataParallel`)
* **Dataset:** **TinyStories** (streaming via Hugging Face `datasets`)
* **Tokenizer:** **GPT-2 BPE** (`vocab_size = 50,257`)
* **Shared config:** `dim=512`, `n_layers=8`, `n_heads=8`, `n_kv_heads=4` (GQA), `hidden_dim=1368` (SwiGLU), `max_seq_len=512`
* **Ablation run:** `100` steps, `batch_size=16` (`8` per GPU), `lr=3e-4` (AdamW)

## 2. 4-Way Architecture Comparison (100 Steps)

| Metric | **Llama-Style Transformer** | **Pure Mamba (SSM)** | **Hybrid (Mamba + Attn)** | **Hybrid + MoE (4E, Top-2)** |
| :--- | :--- | :--- | :--- | :--- |
| **Parameters** | `48.84M` | `39.29M` | `41.68M` | `54.29M` |
| **Step 0 Loss** | `471.18` | `502.37` | `495.42` | `498.22` |
| **Step 99 Loss** | `22.44` | `22.06` | **`20.81`** | `20.89` |
| **Speed** | **`12,614 tok/s`** | `1,570 tok/s` | `2,053 tok/s` | `2,025 tok/s` |
| **GPU 0 Peak Mem** | **`6,848.2 MB`** | `12,911.9 MB` | `11,293.0 MB` | `11,678.9 MB` |
| **GPU 1 Peak Mem** | **`7,073.4 MB`** | `10,178.1 MB` | `10,178.1 MB` | `10,178.1 MB` |

## 3. Key Findings
* **Best quality per parameter:** **Hybrid (Mamba + Attention)** reached the lowest loss (**20.81**) with only **41.68M** parameters. Mixing linear-time state-space layers with periodic attention layers combines smooth memory with exact token recall.
* **MoE overhead at small scale:** Adding **MoE (4 experts, top-2 routing)** increased parameters by **+12.6M** (`54.29M`) and raised memory usage, yet produced a slightly worse loss (**20.89**) and slower speed. Dense **SwiGLU** is more efficient at ~50M scale.
* **Speed & memory trade-off:** The **Llama-style Transformer** ran **6× faster** than the pure-PyTorch **Hybrid** (`12,614` vs. `2,053 tok/s`) and used **~4.5 GB less GPU 0 memory**. PyTorch's native `scaled_dot_product_attention` runs on tensor cores, whereas a Python `for t in range(T)` Mamba loop does not use a fused CUDA scan kernel.

## 4. Extended Training (Llama-Style Transformer)
* **1,500 steps:** Loss dropped to **3.72** at **13,394 tok/s** (GPU 1 peak memory: `14,159.2 MB`).
* **4,000 steps:** Reached coherent English sentences and consistent character names (~32.7M tokens seen).

### Sample Outputs (`prompt="Once upon a time"`)
* **Default sampling (`temperature=0.8`):**
  > Once upon a time, there was a little girl named Timmy. Timmy loved to play outside. One day, Timmy's mommy told him that if he was a good friend, he knew can sharing his toys about the things. Timmy looked at the animals and dizzy. He played with
* **Top-k sampling (`temperature=0.6`, `top_k=40`):**
  > Once upon a time, there was a little girl named Lily. Lily loved her very much. One day, Lily's mommy asked him why he was very tired.
  > Lily replied, "I'm sorry, Lily. I didn't want to play with you. I'll get you a new home."
  > Lily went home and came over to play. She had so much fun playing

## 5. Next Ideas to Explore
* Add a **CosineAnnealingLR** scheduler to reduce loss bouncing during long runs.
* Replace the pure-Python Mamba loop with a fused CUDA kernel (`mamba-ssm`) for a fair speed test.
* Test a smaller custom **8,192 BPE tokenizer** to cut embedding parameters from `~25.7M` to `~4.2M`.
* Benchmark on **FineWeb-Edu** or **PG-19** for harder language and long-context recall.

## 6. Files
* `slm_architecture_explorer.html` — Interactive webpage to toggle model blocks (**RoPE**, **GQA**, **SwiGLU**, **MoE**, **Mamba**) and visualize KV cache scaling.
* `exp_on_foundation_models_organized.ipynb` — Kaggle notebook containing all 4 ablation runs and text generation code.
* `llama_4000.pt` — Saved weights from the 4,000-step Llama-style baseline.
