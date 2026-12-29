"""Runner base: prompt handling, timing and recording around a model's generate / score steps.

A model port subclasses `Runner` (TVM artifact) and `HFRunner` (Hugging Face reference) and
implements `load`, `_generate` and `_loglikelihood`.
"""

from __future__ import annotations

import re
import time
from typing import Any

from dlmeval.run import records


def flag(v) -> bool:
    """A runner argument as a boolean (lm-eval model_args arrive as strings or numbers)."""
    return v not in (False, 0, None, "0", "False", "false", "off", "")


_EMPTY_THINK = re.compile(r"\A\s*<think>\s*</think>\s*")

class Runner:
    backend = "unknown"
    # extra kwargs for tokenizer.apply_chat_template (e.g. Qwen3's enable_thinking=False)
    CHAT_TEMPLATE_KWARGS: dict = {}
    # overrides of CHAT_TEMPLATE_KWARGS for log-likelihood requests (mmlu, gpqa): a model that opens every
    # answer with its own empty think block must have it in the context, or the scored answer letter is
    # out of place (qwen3_bd3lm: MMLU 22.9, chance, without it; 38.6 with it; card 38.8)
    LL_CHAT_TEMPLATE_KWARGS: dict = {}
    # system message prepended to every chat that has none (a port sets it when the model card's
    # usage always sends one, e.g. LLaDA-MoE)
    SYSTEM_PROMPT: str | None = None
    # Qwen3-style models answer a non-thinking prompt with an empty "<think>\n\n</think>\n\n" of their own
    # (the official dllm eval prompt for qwen3_bd3lm, 2026-11-15 fidelity audit). It is not part of the
    # answer; leaving it in breaks code extraction (MBPP scored 0). Stripped from the decoded response only.
    STRIP_EMPTY_THINK: bool = False

    def with_system(self, messages: list[dict]) -> list[dict]:
        if self.SYSTEM_PROMPT is None or (messages and messages[0].get("role") == "system"):
            return messages
        return [{"role": "system", "content": self.SYSTEM_PROMPT}] + list(messages)

    def __init__(self, hf_id: str, hf_revision: str | None, *, device: str = "cuda:0",
                 max_new_tokens: int = 512, already_templated: bool = False, seed: int | None = None,
                 instrumented=False, mem_sample_ms: float = 5.0):
        self.model_name = hf_id
        self.hf_revision = hf_revision
        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        self.already_templated = bool(already_templated)
        self.seed = seed
        self.tokenizer = None
        self.recorder = records.Recorder(hf_id, self.backend)
        # instrumented: time the prefill forwards (dlmeval.run.prefill; two device syncs per prefill). Headline
        # latency comes from uninstrumented runs
        self.instrumented = flag(instrumented)
        self.prefill_timer = None
        # peak memory per request (dlmeval.memory; a host thread, no device sync); 0 turns it off
        self.mem_sample_ms = float(mem_sample_ms)
        self.memory = None

    # -- implemented by the model port ---------------------------------------------------------

    def load(self) -> None:
        """Load the tokenizer and the model (idempotent)."""
        raise NotImplementedError

    def _generate(self, prompt_ids: list[int], max_new_tokens: int, **gen) -> tuple[list[int], dict[str, Any]]:
        """Generated token ids (prompt excluded) and per-request metrics (may set prefill_latency_s)."""
        raise NotImplementedError

    def _loglikelihood(self, context_ids: list[int], continuation_ids: list[int]) -> tuple[float, bool]:
        raise NotImplementedError

    def _sync(self) -> None:
        """Wait for the device (called around the timed region)."""

    def _after_request(self) -> None:
        """Called after every generate / loglikelihood request (outside the timed region)."""

    def _request_metrics_begin(self):
        """State taken before a generate request (outside the timed region); see _request_metrics_end."""
        return None

    def _request_metrics_end(self, state) -> dict[str, Any]:
        """Per-request metrics derived from the begin state, merged into the request's metrics."""
        return {}

    def summary_extra(self) -> dict[str, Any]:
        return {}

    # -- shared --------------------------------------------------------------------------------

    def _memory_start(self) -> None:
        """Start the peak-memory sampler; its baseline is the counter now (call before the model loads)."""
        if self.memory is not None or self.mem_sample_ms <= 0:
            return
        import torch  # noqa: PLC0415

        from dlmeval import memory  # noqa: PLC0415

        if str(self.device).startswith("cuda") and torch.version.hip:  # ROCm torch: the CUDA counter is NVIDIA's NVML
            print("[memory] no peak-memory counter for ROCm: peak_mem_* is not recorded", flush=True)
            return
        self.memory = memory.Sampler(memory.for_device(self.device), self.mem_sample_ms).start()

    def _instrument(self) -> None:
        """Install the prefill timer (instrumented runs; after the model and any compiled forward are in place)."""
        if not self.instrumented or self.prefill_timer is not None:
            return
        from dlmeval.run import prefill  # noqa: PLC0415

        self.prefill_timer = prefill.PrefillTimer(self.model, self._prefill_classify(), self._sync)

    def _prefill_classify(self):
        """classify(call) -> kind: the port's profile spec (dlmeval.models.<port>.profile)."""
        from dlmeval.run import prefill  # noqa: PLC0415

        return prefill.classifier(self)

    def _instrumentation_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"instrumented": self.instrumented}
        if self.memory is not None:
            out["memory_sampler"] = self.memory.summary()
        return out

    def prompt_ids(self, prompt: str) -> list[int]:
        """Token ids of a prompt: as given when already chat-templated (lm-eval
        --apply_chat_template), else wrapped in one user turn of the model's chat template."""
        if self.already_templated:
            return list(self.tokenizer(prompt)["input_ids"])
        messages = self.with_system([{"role": "user", "content": prompt}])
        return list(self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                       **self.CHAT_TEMPLATE_KWARGS))

    def generate(self, prompt: str, *, request_id=None, max_new_tokens: int | None = None,
                 gen_kwargs: dict | None = None) -> records.GenerationResult:
        self.load()
        max_new_tokens = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        ids = self.prompt_ids(prompt)
        state = self._request_metrics_begin()
        if self.prefill_timer is not None:
            self.prefill_timer.begin()
        if self.memory is not None:
            self.memory.begin()
        self._sync()
        start = time.perf_counter()
        out, metrics = self._generate(ids, max_new_tokens, **(gen_kwargs or {}))
        self._sync()
        latency = time.perf_counter() - start
        metrics = {**metrics, **self._request_metrics_end(state)}
        if self.memory is not None:
            peak = self.memory.end()
            metrics.update(peak_mem_bytes=peak, peak_mem_above_baseline_bytes=peak - self.memory.baseline,
                           peak_mem_counter=self.memory.counter.name, peak_mem_scope=self.memory.counter.scope)
        if self.prefill_timer is not None:
            metrics.update(self.prefill_timer.take())
        if "prefill_latency_s" in metrics:
            decode = max(latency - metrics["prefill_latency_s"], 0.0)
            metrics["decode_latency_s"] = decode
            metrics["decode_tokens_per_s"] = len(out) / decode if decode > 0 else 0.0
        response = self.tokenizer.decode(out, skip_special_tokens=True)
        if self.STRIP_EMPTY_THINK:
            response = _EMPTY_THINK.sub("", response, count=1)
        result = records.GenerationResult(
            prompt=prompt, response=response, prompt_tokens=len(ids),
            generated_tokens=len(out), max_new_tokens=max_new_tokens, latency_s=latency, metrics=metrics,
        )
        self.recorder.add(request_id, result)
        self._after_request()
        return result

    def loglikelihood(self, context: str, continuation: str) -> tuple[float, bool]:
        """Log-probability of `continuation` given `context` (lm-eval loglikelihood).

        The split is a tokenization diff (as the official Fast-dLLM eval harness's `_encode_pair`):
        tokenizing the concatenation once and slicing off the context's own token count avoids the
        boundary drift of tokenizing the two strings separately."""
        self.load()
        whole = self.tokenizer(context + continuation, add_special_tokens=False)["input_ids"]
        ctx = self.tokenizer(context, add_special_tokens=False)["input_ids"]
        cont = whole[len(ctx):]
        if not cont:
            return 0.0, True
        out = self._loglikelihood(ctx, cont)
        self._after_request()
        return out

    def write_results(self, results_dir, run_name: str = "run"):
        return self.recorder.write(results_dir, run_name, self.summary_extra())

    def summary(self) -> dict[str, Any]:
        return self.recorder.summary(self.summary_extra())


class HFRunner(Runner):
    """Hugging Face reference: tokenizer + model at the pinned revision on a torch device.

    A port customizes loading with class attributes (AUTO_CLASS, LOAD_KWARGS, CHAT_TEMPLATE_KWARGS)
    and the `_before_load` / `_after_load` hooks (its transformers-compat patches, weight variants).
    """

    backend = "huggingface"
    AUTO_CLASS = "causal_lm"  # dlmeval.hf.AUTO_CLASSES key
    LOAD_KWARGS: dict = {}
    # compile=: off-the-shelf torch.compile of the instance
    # `model.forward`, the decoding loop and module hooks stay eager. name -> (mode, dynamic)
    COMPILE_MODES = {"dyn": ("default", True), "auto": ("default", None), "ro": ("reduce-overhead", None)}

    def __init__(self, *args, torch_dtype="auto", compile: str = "off", compile_backend: str = "inductor", **kwargs):
        super().__init__(*args, **kwargs)
        self.torch_dtype = torch_dtype
        self.model = None
        compile = str(compile)
        if compile != "off" and compile not in self.COMPILE_MODES:
            raise ValueError(f"compile must be off or one of {tuple(self.COMPILE_MODES)}, got {compile!r}")
        if compile == "ro" and not str(self.device).startswith("cuda"):
            raise ValueError("compile=ro (reduce-overhead, CUDA graphs) needs a cuda device")
        self.compile, self.compile_backend = compile, compile_backend  # compile_backend: tests only (eager)
        self._compile_log = None
        self._toolchain_env: dict[str, str] = {}

    def _before_load(self) -> None:
        """Runs before from_pretrained (e.g. symbol shims the remote code imports)."""

    def _after_load(self) -> None:
        """Runs after from_pretrained (e.g. patches on the loaded remote classes)."""

    def _load_model(self):
        """The model with its weights on self.device, in eval mode (the bare-TVM runner swaps this)."""
        from dlmeval import hf  # noqa: PLC0415

        return hf.model(self.model_name, self.hf_revision, self.device, self.torch_dtype,
                        auto_class=self.AUTO_CLASS, **self.LOAD_KWARGS)

    def _model_from_config(self):
        """The model built from its config without loading weights (the bare-TVM runner calls it under
        the meta device): the remote code's classes, methods and config, as `_load_model` would give."""
        import transformers  # noqa: PLC0415

        from dlmeval import hf  # noqa: PLC0415

        config = hf.config(self.model_name, self.hf_revision)
        load_kwargs = dict(self.LOAD_KWARGS)
        attn_impl = load_kwargs.pop("attn_implementation", None)
        for k, v in load_kwargs.items():  # config overrides (e.g. tie_word_embeddings=False)
            setattr(config, k, v)
        dtype = hf._dtype(self.torch_dtype)
        if dtype == "auto":  # from_config takes no "auto": the checkpoint's dtype
            dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None) or "float32"
            dtype = hf._dtype(dtype) if isinstance(dtype, str) else dtype
        kw = {"trust_remote_code": True, "dtype": dtype}
        if attn_impl:
            kw["attn_implementation"] = attn_impl
        return getattr(transformers, hf.AUTO_CLASSES[self.AUTO_CLASS]).from_config(config, **kw)

    def load(self) -> None:
        if self.model is not None:
            return
        import torch  # noqa: PLC0415

        from dlmeval import hf  # noqa: PLC0415

        if self.seed is not None:
            torch.manual_seed(self.seed)
        if self.device.startswith("mps"):
            from dlmeval import mps  # noqa: PLC0415

            mps.install_sdpa_short_query_guard()
        self._memory_start()
        start = time.perf_counter()
        self._before_load()
        self.tokenizer = hf.tokenizer(self.model_name, self.hf_revision)
        self.model = self._load_model()
        self._after_load()
        self._maybe_compile()
        self._sync()
        self._instrument()
        self.recorder.load_latency_s = time.perf_counter() - start

    def _maybe_compile(self) -> None:
        """compile != off: replace the instance attribute `model.forward` by its torch.compile'd version.
        Every decoder calls the model through __call__ -> self.forward, so all forwards go through it;
        nothing else (recompile limit, cudagraph settings, caches) is changed."""
        if self.compile == "off":
            return
        import torch  # noqa: PLC0415

        if self.compile_backend == "inductor" and self.device.startswith("cuda"):
            self._toolchain_env = _triton_toolchain_env()
        mode, dynamic = self.COMPILE_MODES[self.compile]
        self._compile_log = log = _CompileLog.install()
        # The backend is torch's own (the inductor wrapper torch.compile builds for backend="inductor", same mode
        # and dynamic; or "eager"), wrapped only to count compiled-graph calls: a forward that runs no compiled graph
        # fell back to eager.
        if self.compile_backend == "inductor":
            inner = torch._TorchCompileInductorWrapper(None if mode == "default" else mode, None, dynamic)
        elif self.compile_backend == "eager":
            inner = lambda gm, example_inputs: gm.forward  # noqa: E731
        else:
            inner = None
        backend = log.counting_backend(inner) if inner is not None else self.compile_backend
        compiled = torch.compile(self.model.forward, dynamic=dynamic, backend=backend)

        def forward(*args, **kwargs):  # outside the compiled frame: counts forwards and those that ran a graph
            before = log.graph_calls
            try:
                return compiled(*args, **kwargs)
            finally:
                log.forwards += 1
                log.forwards_compiled += log.graph_calls > before

        self.model.forward = forward

    def _request_metrics_begin(self):
        return None if self._compile_log is None else self._compile_log.snapshot()

    def _request_metrics_end(self, state) -> dict[str, Any]:
        return {} if state is None else self._compile_log.delta(state)

    def _sync(self) -> None:
        import torch  # noqa: PLC0415

        if self.device.startswith("mps"):
            torch.mps.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

    # MPS: the caching allocator keeps blocks for every new tensor shape and never returns them, so a
    # long task's process footprint only grows (on m4, MMLU grew to 12.8-19.4 GiB and the watchdog killed it).
    # The cache is emptied after every MPS_EMPTY_CACHE_EVERY requests, and the driver allocation is
    # sampled there for a peak figure.
    MPS_EMPTY_CACHE_EVERY = 8
    _requests_done = 0
    _mps_driver_peak = 0

    def _after_request(self) -> None:
        if not self.device.startswith("mps"):
            return
        self._requests_done += 1
        if self._requests_done % self.MPS_EMPTY_CACHE_EVERY:
            return
        import torch  # noqa: PLC0415

        self._mps_driver_peak = max(self._mps_driver_peak, torch.mps.driver_allocated_memory())
        torch.mps.empty_cache()

    def summary_extra(self) -> dict[str, Any]:
        import torch  # noqa: PLC0415
        import transformers  # noqa: PLC0415

        cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        name = torch.cuda.get_device_name() if cuda else self.device
        mem = {}
        if cuda:  # peak tensor memory of this process (excludes the CUDA context)
            mem["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            mem["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        elif self.device.startswith("mps"):  # Metal driver allocation at the end of the run
            mem["mps_driver_allocated_gib"] = round(torch.mps.driver_allocated_memory() / 2**30, 3)
            # max over the samples taken before each periodic empty_cache (cache included)
            mem["mps_driver_allocated_peak_gib"] = round(self._mps_driver_peak / 2**30, 3)
        out = {"device": self.device, "device_name": name, "torch": torch.__version__,
               "transformers": transformers.__version__, "torch_dtype": str(self.torch_dtype),
               "hf_revision": self.hf_revision, "memory": mem, **self._instrumentation_summary()}
        if self.compile != "off":
            import os  # noqa: PLC0415

            mode, dynamic = self.COMPILE_MODES[self.compile]
            out["compile"] = {"name": self.compile, "mode": mode, "dynamic": dynamic, "backend": self.compile_backend,
                              "inductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
                              "toolchain_env": self._toolchain_env,
                              **(self._compile_log.totals() if self._compile_log else {})}
        return out


def _triton_toolchain_env(cuda_home: str = "/usr/local/cuda") -> dict[str, str]:
    """Point a Triton wheel without bundled CUDA tools at the system toolkit; returns what it set.

    PyPI Triton bundles ptxas and cuda.h under triton/backends/nvidia/; the jetson-ai-lab 3.6.0 wheel (orin)
    ships neither, so every Inductor compile fails ("Cannot find ptxas", "cuda.h: No such file") unless
    TRITON_PTXAS_PATH and CPATH name the system CUDA. Only unset
    variables are filled, and only when the bundled tool is missing, so ws (bundled tools) is unchanged."""
    import importlib.util  # noqa: PLC0415
    import os  # noqa: PLC0415

    spec = importlib.util.find_spec("triton")
    if spec is None or not spec.submodule_search_locations:
        return {}
    nv = os.path.join(list(spec.submodule_search_locations)[0], "backends", "nvidia")
    out: dict[str, str] = {}
    ptxas = os.path.join(cuda_home, "bin", "ptxas")
    if (not os.environ.get("TRITON_PTXAS_PATH") and not os.path.exists(os.path.join(nv, "bin", "ptxas"))
            and os.path.exists(ptxas)):
        out["TRITON_PTXAS_PATH"] = os.environ["TRITON_PTXAS_PATH"] = ptxas
    inc = os.path.join(cuda_home, "include")
    cpath = os.environ.get("CPATH", "")
    if (not os.path.exists(os.path.join(nv, "include", "cuda.h")) and os.path.exists(os.path.join(inc, "cuda.h"))
            and inc not in cpath.split(os.pathsep)):
        out["CPATH"] = os.environ["CPATH"] = inc + (os.pathsep + cpath if cpath else "")
    if out:
        print(f"[hf] Triton without bundled CUDA tools: set {out}", flush=True)
    return out


class _CompileLog:
    """Process-wide torch.compile counters (torch._dynamo.utils.counters) plus the recompile-limit
    warnings dynamo logs (it has no counter for them): snapshots and per-request deltas."""

    _instance = None

    def __init__(self):
        import logging  # noqa: PLC0415

        self.limit_hits: list[str] = []
        self.graph_calls = 0  # calls of compiled graphs (counting_backend)
        self.forwards = 0  # top-level model forwards (HFRunner._maybe_compile's wrapper)
        self.forwards_compiled = 0  # ... of which ran at least one compiled graph
        log = self

        class _Handler(logging.Handler):
            def emit(self, record):
                msg = record.getMessage()
                if "torch._dynamo hit config." in msg:
                    log.limit_hits.append(msg.splitlines()[0] + " " + " ".join(l.strip() for l in msg.splitlines()[1:3]))

        logging.getLogger("torch._dynamo.convert_frame").addHandler(_Handler(level=logging.WARNING))

    @classmethod
    def install(cls) -> "_CompileLog":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def counting_backend(self, inner):
        """A torch.compile backend: `inner`'s compiled callable, counted per call."""
        log = self

        def backend(gm, example_inputs):
            fn = inner(gm, example_inputs)

            def run(*args):
                log.graph_calls += 1
                return fn(*args)

            return run

        return backend

    @staticmethod
    def _counters() -> dict:
        from torch._dynamo.utils import counters  # noqa: PLC0415

        return counters

    def snapshot(self) -> dict:
        c = self._counters()
        return {"graphs": c["stats"]["unique_graphs"], "breaks": sum(c["graph_break"].values()),
                "cg_skips": c["inductor"]["cudagraph_skips"], "frames": c["frames"]["total"],
                "limit_hits": len(self.limit_hits), "graph_calls": self.graph_calls, "forwards": self.forwards,
                "forwards_compiled": self.forwards_compiled}

    def delta(self, before: dict) -> dict:
        now = self.snapshot()
        return {"dynamo_graphs_compiled": now["graphs"] - before["graphs"],
                "graph_breaks": now["breaks"] - before["breaks"],
                "cudagraph_skips": now["cg_skips"] - before["cg_skips"],
                "dynamo_frames": now["frames"] - before["frames"],
                "recompile_limit_hits": now["limit_hits"] - before["limit_hits"],
                "compiled_graph_calls": now["graph_calls"] - before["graph_calls"],
                "forwards": now["forwards"] - before["forwards"],
                "forwards_compiled": now["forwards_compiled"] - before["forwards_compiled"]}

    def totals(self) -> dict:
        c = self._counters()
        top = sorted(c["graph_break"].items(), key=lambda kv: -kv[1])[:10]
        return {"dynamo_graphs_compiled": c["stats"]["unique_graphs"], "graph_breaks": sum(c["graph_break"].values()),
                "graph_break_reasons": [{"reason": k[:300], "count": v} for k, v in top],
                "cudagraph_skips": c["inductor"]["cudagraph_skips"],
                "recompile_limit_hits": self.limit_hits[:20], "compiled_graph_calls": self.graph_calls,
                "forwards": self.forwards, "forwards_compiled": self.forwards_compiled}
