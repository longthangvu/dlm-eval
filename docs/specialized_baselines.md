# Specialized DLM inference engines as baselines

> **Status (2026-12-22):** the compatibility check is done. Every candidate below was checked from its primary
> documentation. The ws candidates still have to pass the gate (bottom) before they become rows, and none is in
> `configs/` yet.

Besides B0 (HF eager) and B1 (`torch.compile`), the evaluation compares against inference engines made for
diffusion language models, where one is comparable. There are two classes of comparison, and they are kept apart:

- **Controlled** (`B5c_<engine>`): the same checkpoint and revision, the same decoding algorithm and parameters
  (block size, steps, threshold, block cache, window), and the same dtype (bf16; fp16 on m4). This class isolates
  the implementation.
- **Competitive end-to-end** (`B5e_<engine>`): the engine's own decoding optimizations are allowed when four things
  are comparable:
  - the checkpoint;
  - the generation settings (budget, prompts, chat template);
  - the measured quality, under this repository's protocol, reported next to latency;
  - the hardware.

Each candidate is checked against both classes on each machine: x86 with sm_89, Jetson aarch64 with sm_87, and
Apple Metal. The candidates are the models' official inference code, engines that list block-diffusion support, and
Metal or MLX ports. A row is added only where its class's criteria hold. No unrelated checkpoint is introduced. A
candidate that fails is recorded below with the reason.

Our decoding settings are in `dlmeval/models/<model>/config.py`. All runs are greedy and batch 1, with 2048 new
tokens:
- SDAR: block 4, 4 steps, low-confidence dynamic remasking, threshold 0.9.
- Nemotron: the card's dLM mode, block 32, threshold 0.9.
- Fast-dLLM v2: block 32, sub-block 8, threshold 0.9, block cache.

| engine | model(s) | machines | controlled | competitive | reason / notes |
|---|---|---|---|---|---|
| vLLM `nemotron_dllm` (merged 2026-11-17) | Nemotron-3B | ws | candidate | if the gate differs | block 32, threshold 0.9, at least one reveal per step, bf16: the card's dLM policy. orin: Jetson vLLM builds (≤ 0.10.x on JetPack 6) predate it. m4: CUDA only |
| SGLang `NemotronFastDiffuser` (merged 2026-12-03) | Nemotron-3B | ws | candidate | if the gate differs | threshold 0.9, block from the checkpoint; token parity with the model card claimed on the 8B. The 3B and Ada GPUs are not listed. orin, m4: no build |
| LMDeploy PyTorch engine | SDAR-1.7B | ws | candidate | if the gate differs | lists SDAR 1.7B–30B; `dllm_block_length=4`, `dllm_denoising_steps=4`, `low_confidence_dynamic`, threshold 0.9 (default 0.85: set it), bf16, `do_sample=False`. orin: needs a source build on CUDA 12.6 (not attempted). m4: CUDA only |
| JetEngine | SDAR-1.7B | ws | candidate | if the gate differs | lists SDAR-1.7B-Chat at block 4; `low_confidence_dynamic` falls back to the leftmost position (the gate checks this against the reference). Needs flash-attn. orin: not attempted. m4: CUDA only |
| Diffulex | SDAR-1.7B, Fast-dLLM v2 | ws | only if a strategy reproduces the reference | candidate | MultiBD / Fast-dLLM-v2 Dual Cache strategies; `main` needs CUDA 13 and `vllm==0.23.0`. orin: CUDA 12.6. m4: CUDA only |
| SGLang `LowConfidence` | SDAR-1.7B | ws | unverified | fallback | lists SDAR-8B and SDAR-30B-A3B only; steps and fallback rule not documented. Kept as a fallback behind LMDeploy and JetEngine |
| dInfer | — | — | no | no | LLaDA, LLaDA-MoE and LLaDA2 only |
| llama.cpp diffusion | — | — | no | no | Dream, LLaDA and RND1 only; a GGUF of ours would decode autoregressively |
| MLX (mlx-lm, mlx-vlm) | Nemotron-3B (4-bit) | m4 | no | no | the only conversion is 4-bit (a different checkpoint), and its diffusion mode is undocumented; no model files for SDAR or Fast-dLLM v2 |
| MLC-LLM, TensorRT Edge-LLM | — | — | no | no | autoregressive decoding only |
| official Transformers code | all | all | — | — | this is B0 (and B1 when compiled) |

**Per machine:**
- **m4:** no engine implements these models' diffusion decoding on Metal or MLX.
- **orin:** none is usable as found on JetPack 6.2.1 / CUDA 12.6.
- **ws:** six candidates (above), each pending the gate.

**Fast-dLLM v2:** its only engine candidate is Diffulex. The official repository ships Transformers code, and lists
vLLM support as future work.

## The gate

Each ws candidate runs in its own virtual environment. It decodes gsm8k ids 0–9 at batch 1: greedy, bf16, our
prompts, our 2048-token budget. A thin client writes this repository's record schema. The latency is measured at
the client, after the warm-up.

`python -m dlmeval.report.gate gsm8k --run <engine run> --ref <B0 run>` then decides:
- **identical on 10/10:** the engine is a controlled row (`B5c_<engine>`).
- **otherwise:** the engine is a competitive row (`B5e_<engine>`), and its quality on the seven tasks under this
  repository's protocol is reported next to its latency.

An engine that does not run is listed here with its error.
