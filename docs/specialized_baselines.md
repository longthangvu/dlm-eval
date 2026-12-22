# Specialized DLM inference engines as baselines

> **Not filled in yet.** The compatibility check of each candidate engine is still in progress. This page will list
> every candidate and the outcome: included as a row, or why it is not comparable.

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

| engine | model(s) | machines | controlled | competitive | reason / notes |
|---|---|---|---|---|---|
| | | | | | |
