"""Start, wait for and stop inference servers, one per engine and model."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from scripts.bench.common import STOP

HOME = Path.home()
VLLM_BIN = os.environ.get("BENCH_VLLM_BIN", str(HOME / "work/venv/bin/vllm"))
SGLANG_PY = os.environ.get("BENCH_SGLANG_PY", str(HOME / "work/venv-sglang/bin/python"))
TRTLLM_IMAGE = os.environ.get("BENCH_TRTLLM_IMAGE", "nvcr.io/nvidia/tensorrt-llm/release:1.3.0")
SGLANG_IMAGE = os.environ.get("BENCH_SGLANG_IMAGE", "lmsysorg/sglang:latest")
PORTS = {"vllm": 8000, "sglang": 8001, "sglang_docker": 8003, "trtllm": 8002}
DOCKER_ENGINES = ("trtllm", "sglang_docker")
DOCKER_NAME = {"trtllm": "bench_trtllm", "sglang_docker": "bench_sglang"}
HF_MOUNT = ["-v", f"{HOME}/.cache/huggingface:/root/.cache/huggingface"]


def get(url: str, timeout: float = 5) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:
        return None


class Server:
    """One engine serving one model. ``flags`` records every non-default setting."""

    def __init__(self, engine: str, model: str, log_path: Path, max_num_seqs: int | None = None,
                 mem_fraction: float = 0.92, setup_timeout: int = 1800, extra_args: list[str] | None = None,
                 speculative_config: dict | None = None, quantization: str | None = None,
                 max_num_batched_tokens: int | None = None, llm_api_options: dict | None = None,
                 dtype: str = "bfloat16", enable_prefix_caching: bool = True,
                 max_seq_len: int = 4096, standalone_draft: bool = False,
                 profile_dir: Path | None = None, extra_env: dict | None = None) -> None:
        self.engine, self.model, self.log_path = engine, model, log_path
        self.dtype = dtype
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.max_seq_len = int(max_seq_len)
        self.standalone_draft = bool(standalone_draft)
        self.max_num_seqs, self.mem_fraction, self.setup_timeout = max_num_seqs, mem_fraction, setup_timeout
        self.extra_args = [str(a) for a in (extra_args or [])]
        self.speculative_config, self.quantization = speculative_config, quantization
        # None: 4096 whenever max_num_seqs is set (Experiment 7's production setting); 0: leave the engine default.
        self.max_num_batched_tokens = max_num_batched_tokens
        self.llm_api_options = llm_api_options
        self.profile_dir = Path(profile_dir) if profile_dir else None
        # SGLang 1.0 refuses /start_profile (403) unless the server has an admin key and the request sends it.
        self.admin_key = "sllm-profile" if profile_dir and engine in ("sglang", "sglang_docker") else None
        self.extra_env = {str(k): str(v) for k, v in (extra_env or {}).items()}
        self.proc: subprocess.Popen | None = None
        self.port = PORTS[engine]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.load_seconds: float | None = None
        self.flags: list[str] = []

    def command(self) -> list[str]:
        m = self.model
        if self.engine == "vllm":
            pc_flag = "--enable-prefix-caching" if self.enable_prefix_caching else "--no-enable-prefix-caching"
            cmd = [VLLM_BIN, "serve", m, "--port", str(self.port), "--dtype", self.dtype,
                   "--max-model-len", str(self.max_seq_len), "--gpu-memory-utilization", str(self.mem_fraction),
                   pc_flag, "--limit-mm-per-prompt", '{"image":0,"video":0}',
                   "--language-model-only"]
            if self.max_num_seqs:
                cmd += ["--max-num-seqs", str(self.max_num_seqs)]
            mnbt = 4096 if (self.max_num_batched_tokens is None and self.max_num_seqs) else self.max_num_batched_tokens
            if mnbt:
                cmd += ["--max-num-batched-tokens", str(mnbt)]
            if self.quantization:
                cmd += ["--quantization", self.quantization]
            if self.speculative_config:
                cmd += ["--speculative-config", json.dumps(self.speculative_config, separators=(",", ":"))]
            if self.profile_dir:
                # vLLM 0.33 serves /start_profile and /stop_profile only with --profiler-config
                # (VLLM_TORCH_PROFILER_DIR no longer enables it; the endpoints returned 404 in experiment 15).
                self.profile_dir.mkdir(parents=True, exist_ok=True)
                cmd += ["--profiler-config", json.dumps({
                    "profiler": "torch", "torch_profiler_dir": str(self.profile_dir.resolve()),
                    "torch_profiler_with_stack": False, "torch_profiler_record_shapes": False,
                    "torch_profiler_use_gzip": True, "torch_profiler_dump_cuda_time_total": True,
                }, separators=(",", ":"))]
            return cmd + self.extra_args
        if self.engine == "sglang":
            return [SGLANG_PY, "-m", "sglang.launch_server", "--model-path", m, "--port", str(self.port),
                    "--dtype", "bfloat16", "--context-length", str(self.max_seq_len),
                    "--mem-fraction-static", str(min(self.mem_fraction, 0.88)), "--host", "127.0.0.1",
                    # This VM image has no nvcc, so FlashInfer cannot JIT-compile. Not an engine default.
                    "--attention-backend", "triton", "--sampling-backend", "pytorch"]
        if self.engine == "sglang_docker":
            # Official image: nvcc, FlashInfer and the engine's own defaults. Only required flags are set here;
            # everything else a variant changes is in extra_args.
            docker_extra: list[str] = []
            env = dict(self.extra_env)
            if self.profile_dir:
                self.profile_dir.mkdir(parents=True, exist_ok=True)
                docker_extra += ["-v", f"{self.profile_dir.resolve()}:/profiles"]
                env.setdefault("SGLANG_TORCH_PROFILER_DIR", "/profiles")
            for key, value in env.items():
                docker_extra += ["-e", f"{key}={value}"]
            return ["docker", "run", "--rm", "--gpus", "all", "--ipc=host", "--network=host", *HF_MOUNT,
                    *docker_extra, "--name", DOCKER_NAME[self.engine], SGLANG_IMAGE,
                    "python3", "-m", "sglang.launch_server", "--model-path", m, "--host", "127.0.0.1",
                    "--port", str(self.port), "--dtype", "bfloat16", "--context-length", str(self.max_seq_len),
                    *(["--admin-api-key", self.admin_key] if self.admin_key else []),
                    *self.extra_args]
        if self.engine == "trtllm":
            opts: list[str] = []
            if self.llm_api_options:  # settings the CLI may not expose go through the LLM API options file
                path = HOME / "work" / "trtllm_opts.yaml"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(f"{k}: {json.dumps(v)}\n" for k, v in self.llm_api_options.items()))
                opts = ["-v", f"{path}:/opts/llm_api.yaml:ro"]
            return ["docker", "run", "--rm", "--gpus", "all", "--ipc=host", "--network=host",
                    "--ulimit", "memlock=-1", "--ulimit", "stack=67108864", *HF_MOUNT, *opts,
                    "--name", DOCKER_NAME[self.engine], TRTLLM_IMAGE,
                    "trtllm-serve", m, "--port", str(self.port), "--host", "127.0.0.1",
                    "--backend", "pytorch", "--max_seq_len", str(self.max_seq_len),
                    "--kv_cache_free_gpu_memory_fraction", str(self.mem_fraction),
                    *(["--extra_llm_api_options", "/opts/llm_api.yaml"] if self.llm_api_options else []),
                    *self.extra_args]
        raise ValueError(self.engine)

    def extra_body(self, ignore_eos: bool) -> dict:
        """Per-request fields that differ by engine. Production keeps the stop string in the text."""
        body: dict = {"top_k": 3}
        if ignore_eos:
            body["ignore_eos"] = True
            return body
        body["stop"] = STOP
        if self.engine == "vllm":
            body["include_stop_str_in_output"] = True
        elif self.engine in ("sglang", "sglang_docker"):
            body["no_stop_trim"] = True
        elif self.engine == "trtllm":
            body["include_stop_str_in_output"] = True  # ignored if unsupported; the driver restores it if missing
        return body

    def subprocess_env(self) -> dict[str, str]:
        env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"}
        env.update(self.extra_env)
        if self.engine == "vllm" and self.standalone_draft:
            shim_dir = str(Path(__file__).resolve().parent / "draft_shim")
            repo_root = str(Path(__file__).resolve().parents[2])
            existing = env.get("PYTHONPATH", "")
            parts = [shim_dir, repo_root] + ([existing] if existing else [])
            env["PYTHONPATH"] = os.pathsep.join(parts)
            env["SLLM_STANDALONE_DRAFT"] = "1"
        if self.engine == "sglang":  # exp 7 venv path, kept for reference
            # The VM image has no system CUDA toolkit. The SGLang venv carries nvcc and ninja from pip.
            venv = Path(SGLANG_PY).parent
            cu = next((venv.parent / "lib").glob("python3*/site-packages/nvidia/cu13"), None) \
                or next((venv.parent / "lib").glob("python3*/site-packages/nvidia/cu12"), None)
            env["PATH"] = f"{venv}:{cu / 'bin' if cu else ''}:{env.get('PATH', '')}"
            if cu:
                env["CUDA_HOME"] = str(cu)
        return env

    def start(self) -> float:
        cmd = self.command()
        self.flags = cmd
        env = self.subprocess_env()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w")
        t0 = time.time()
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
        while time.time() - t0 < self.setup_timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.engine} exited with {self.proc.returncode}; see {self.log_path}")
            if get(f"{self.base_url}/v1/models", 3):
                self.load_seconds = time.time() - t0
                return self.load_seconds
            time.sleep(5)
        raise TimeoutError(f"{self.engine} not ready after {self.setup_timeout}s; see {self.log_path}")

    def log_facts(self) -> dict:
        text = self.log_path.read_text(errors="replace") if self.log_path.exists() else ""
        out = {}
        for key, pat in (("max_concurrency_x", r"Maximum concurrency for [0-9,]+ tokens per request: ([0-9.]+)x"),
                         ("sglang_max_running_requests", r"max_running_requests=(\d+)"),
                         ("sglang_max_total_tokens", r"max_total_num_tokens=(\d+)"),
                         ("weights_gb", r"Model loading took ([0-9.]+) GiB"),
                         ("kv_cache_gb", r"(?:Available KV cache memory|KV cache.*?size)[: ]+([0-9.]+) GiB")):
            m = re.search(pat, text)
            out[key] = float(m.group(1)) if m else None
        out["prefix_cache_disabled_in_log"] = bool(re.search(
            r"(?:prefix caching is not supported|disabling prefix caching|prefix caching.*disabled)",
            text, re.I,
        ))
        return out

    def prefix_counters(self) -> tuple[float, float] | None:
        if self.engine != "vllm":
            return None
        text = get(f"{self.base_url}/metrics")
        if not text:
            return None
        def val(name: str) -> float:
            m = re.search(rf"^{name}(?:{{[^}}]*}})?\s+([0-9.e+]+)", text, re.M)
            return float(m.group(1)) if m else 0.0
        return val("vllm:prefix_cache_hits_total"), val("vllm:prefix_cache_queries_total")

    def stop(self) -> None:
        for name in DOCKER_NAME.values():  # a docker client being killed does not stop its container
            try:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            except FileNotFoundError:  # a VM without docker (the Spot VM): nothing to remove
                break
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=60)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        # Stuck engine cores can hold the GPU; kill by pid, never by pattern.
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.split()
        for pid in out:
            if int(pid) == os.getpid():  # the driver may hold a CUDA context from in-process Transformers cells
                continue
            try:
                os.kill(int(pid), signal.SIGKILL)
            except Exception:
                pass
        time.sleep(8)


    # ---- diagnostics used by the variant benchmark (Experiment 8) -------------------------------------

    def post_json(self, path: str, payload: dict | None, timeout: float = 60) -> tuple[int, str]:
        """POST a JSON body. Returns (status, body). Status 0 means the connection failed."""
        data = None if payload is None else json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"} if data is not None else {}
        if self.admin_key:
            headers["Authorization"] = f"Bearer {self.admin_key}"
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read(4000).decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(800).decode("utf-8", "replace")
        except Exception as exc:
            return 0, repr(exc)[:400]

    def metrics_text(self) -> str:
        return get(f"{self.base_url}/metrics", 10) or ""

    def server_info(self) -> dict | None:
        """SGLang reports its resolved settings (running-request cap, token pool) here."""
        if self.engine not in ("sglang", "sglang_docker"):
            return None
        for path in ("/get_server_info", "/server_info"):
            text = get(f"{self.base_url}{path}", 10)
            if text:
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return {"raw": text[:4000]}
        return None

    def counter(self, name: str) -> float | None:
        """A cumulative vLLM counter from /metrics (e.g. ``num_preemptions``); None if the server does not report it."""
        if self.engine != "vllm":
            return None
        text = self.metrics_text()
        m = re.search(rf"^vllm:{name}(?:_total)?(?:{{[^}}]*}})?\s+([0-9.e+]+)\s*$", text, re.M)
        return float(m.group(1)) if m else None

    def alive(self) -> bool:
        return bool(self.proc and self.proc.poll() is None and get(f"{self.base_url}/v1/models", 5))

    def spec_counters(self) -> dict[str, float] | None:
        """vLLM speculative-decoding counters (cumulative). Names matched loosely: they differ by version."""
        if self.engine != "vllm" or not self.speculative_config:
            return None
        text = self.metrics_text()
        out: dict[str, float] = {}
        for key, pat in (("drafts", r"spec_decode_num_drafts(?:_total)?"),
                         ("draft_tokens", r"spec_decode_num_draft_tokens(?:_total)?"),
                         ("accepted", r"spec_decode_num_accepted_tokens(?:_total)?")):
            m = re.search(rf"^vllm:{pat}(?:{{[^}}]*}})?\s+([0-9.e+]+)\s*$", text, re.M)
            out[key] = float(m.group(1)) if m else 0.0
        return out


def spec_delta(before: dict | None, after: dict | None) -> dict:
    """Acceptance rate and mean accepted length (including the target's own token) over one cell."""
    if not before or not after:
        return {"spec_acceptance_rate": None, "spec_mean_accepted_tokens": None}
    d = {k: after[k] - before[k] for k in after}
    rate = d["accepted"] / d["draft_tokens"] if d["draft_tokens"] > 0 else None
    mean_len = 1 + d["accepted"] / d["drafts"] if d["drafts"] > 0 else None
    return {"spec_acceptance_rate": rate, "spec_mean_accepted_tokens": mean_len}


def gpu_used_mib() -> int | None:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def ensure_gpu_free(limit_mib: int = 600, wait_s: int = 90) -> int | None:
    """Kill leftover GPU processes by pid (never by pattern), then wait for memory to drop. Returns MiB used."""
    for _ in range(max(1, wait_s // 5)):
        used = gpu_used_mib()
        if used is None or used <= limit_mib:
            return used
        for pid in subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.split():
            if int(pid) != os.getpid():
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except Exception:
                    pass
        time.sleep(5)
    return gpu_used_mib()


def docker_flags(image: str, cmd: list[str]) -> str:
    """Help text of an engine inside its image; used to skip variants whose flags this version lacks."""
    r = subprocess.run(["docker", "run", "--rm", image, *cmd, "--help"], capture_output=True, text=True, timeout=600)
    return (r.stdout or "") + (r.stderr or "")


def unsupported_flags(help_text: str, args: list[str]) -> list[str]:
    return [a for a in args if a.startswith("--") and a not in help_text]
