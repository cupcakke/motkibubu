import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

APP_NAME = "jaide-status-bench"
LOCAL_PROJECT_DIR = Path(__file__).resolve().parents[1]
PROJECT_MOUNT_PATH = Path("/workspace/jaide")
DATA_MOUNT_PATH = Path("/data")
CHECKPOINT_MOUNT_PATH = Path("/checkpoints")
REPORT_MOUNT_PATH = Path("/reports")
BUILD_MOUNT_PATH = Path("/build_artifacts")

IGNORE_PATTERNS = [
    ".git",
    ".zig-cache",
    "zig-out",
    ".venv",
    ".venv-modal",
    "__pycache__",
    "*.o",
    "*.a",
    "*.bin",
    ".local",
    ".cache",
    ".upm",
    ".pythonlibs",
    ".config",
]

GPU_SPEC = os.environ.get("JAIDE_BENCH_GPU", "B200+:1")
TIMEOUT_SEC = int(os.environ.get("JAIDE_BENCH_TIMEOUT", "86400"))
CPU_TIMEOUT_SEC = int(os.environ.get("JAIDE_CPU_TIMEOUT", "7200"))
MODEL_DIM = int(os.environ.get("JAIDE_BENCH_MODEL_DIM", "5120"))
NUM_LAYERS = int(os.environ.get("JAIDE_BENCH_LAYERS", "54"))
BATCH_SIZE = int(os.environ.get("JAIDE_BENCH_BATCH", "2"))
EPOCHS = int(os.environ.get("JAIDE_BENCH_EPOCHS", "3"))
SAMPLE_CAP = int(os.environ.get("JAIDE_BENCH_SAMPLE_CAP", "50000"))
MAX_SEQ_LEN = int(os.environ.get("JAIDE_BENCH_MAX_SEQ_LEN", "256"))
LEARNING_RATE = os.environ.get("JAIDE_BENCH_LR", "0.0001")
REASONING_CYCLES = int(os.environ.get("JAIDE_BENCH_REASONING_CYCLES", "1"))
RELATIONAL_PASS_INTERVAL = int(os.environ.get("JAIDE_BENCH_RELATIONAL_PASS_INTERVAL", "50"))

EDGE_SLOTS_PER_NODE = 3
GRAPH_SENTINEL_COUNT = 6


def _load_release_pins() -> Dict[str, str]:
    pins: Dict[str, str] = {}
    release_path = LOCAL_PROJECT_DIR / "scripts" / "futhark.release"
    with open(release_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            pins[key] = value
    for required in ("FUTHARK_VERSION", "FUTHARK_URL", "FUTHARK_SHA256", "ZIG_VERSION", "ZIG_URL"):
        if not pins.get(required):
            raise ValueError(f"scripts/futhark.release is missing {required}")
    return pins


PINS = _load_release_pins()

app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name("jaide-bench-data", create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("jaide-bench-checkpoints", create_if_missing=True)
report_volume = modal.Volume.from_name("jaide-bench-reports", create_if_missing=True)
build_volume = modal.Volume.from_name("jaide-bench-build", create_if_missing=True)

_zig_archive = os.path.basename(PINS["ZIG_URL"].rsplit("/", 1)[-1]).removesuffix(".tar.xz")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04",
        add_python="3.11",
    )
    .entrypoint([])
    .run_commands(
        "DEBIAN_FRONTEND=noninteractive apt-get update",
        "DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-change-held-packages "
        "git curl xz-utils build-essential wget ca-certificates pkg-config "
        "libnccl2 libnccl-dev opencl-headers ocl-icd-opencl-dev jq",
        "rm -rf /var/lib/apt/lists/*",
    )
    .pip_install("pyarrow", "requests", "zstandard", "datasets", "huggingface_hub", "hf_xet")
    .run_commands(
        "mkdir -p /opt",
        f"curl -fsSL {PINS['ZIG_URL']} | tar -xJ -C /opt",
        f"ln -sf /opt/{_zig_archive}/zig /usr/local/bin/zig",
        "zig version",
    )
    .run_commands(
        f"curl -fsSL {PINS['FUTHARK_URL']} -o /tmp/futhark.tar.xz",
        f"echo '{PINS['FUTHARK_SHA256']}  /tmp/futhark.tar.xz' | sha256sum --check --status",
        "mkdir -p /opt/futhark",
        "tar -xJf /tmp/futhark.tar.xz -C /opt/futhark --strip-components=1",
        "ln -sf /opt/futhark/bin/futhark /usr/local/bin/futhark",
        "rm /tmp/futhark.tar.xz",
        "futhark --version",
        f"test \"$(futhark --version | awk '{{print $2}}')\" = \"{PINS['FUTHARK_VERSION']}\" || "
        f"(echo 'futhark version mismatch, expected {PINS['FUTHARK_VERSION']}' && exit 1)",
    )
    .env(
        {
            "PATH": f"/opt/{_zig_archive}:/opt/futhark/bin:"
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs",
            "HF_HOME": "/data/hf_home",
            "HF_DATASETS_CACHE": "/data/hf_datasets_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
    .add_local_dir(
        str(LOCAL_PROJECT_DIR),
        remote_path=str(PROJECT_MOUNT_PATH),
        ignore=IGNORE_PATTERNS,
    )
)


def _log(msg: str) -> None:
    print(f"[bench] {msg}", flush=True)


def _terminate_process_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    proc.wait()


def _run(
    cmd: List[str],
    cwd: str,
    env: Optional[Dict[str, str]] = None,
    check: bool = True,
    timeout: int = 900,
    input_bytes: Optional[bytes] = None,
) -> Tuple[int, str, float]:
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    _log(f">>> {' '.join(cmd)}  (cwd={cwd})")
    t0 = time.monotonic()
    deadline = t0 + timeout
    stdin_mode = subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=stdin_mode,
        bufsize=0,
        start_new_session=True,
    )
    if proc.stdout is None:
        _terminate_process_group(proc)
        raise RuntimeError("subprocess stdout pipe was not created")
    if input_bytes is not None:
        if proc.stdin is None:
            _terminate_process_group(proc)
            raise RuntimeError("subprocess stdin pipe was not created")
        try:
            proc.stdin.write(input_bytes)
            proc.stdin.flush()
        finally:
            proc.stdin.close()
    selector = selectors.DefaultSelector()
    selector.register(proc.stdout, selectors.EVENT_READ)
    output_chunks: List[bytes] = []
    timed_out = False
    try:
        while True:
            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                _terminate_process_group(proc)
                break
            if proc.poll() is not None:
                remaining = proc.stdout.read()
                if remaining:
                    print(remaining.decode("utf-8", errors="replace"), end="", flush=True)
                    output_chunks.append(remaining)
                break
            events = selector.select(timeout=min(1.0, deadline - now))
            for key, _ in events:
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
                output_chunks.append(chunk)
        if proc.poll() is None:
            proc.wait()
    finally:
        selector.close()
        proc.stdout.close()
    dt = time.monotonic() - t0
    out = b"".join(output_chunks).decode("utf-8", errors="replace")
    _log(f"<<< exit={proc.returncode}  dt={dt:.2f}s")
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout, output=out.encode("utf-8"))
    if check and proc.returncode != 0:
        raise SystemExit(f"command failed rc={proc.returncode}: {' '.join(cmd)}")
    return proc.returncode, out, dt


def _write_report(report_dir: Path, name: str, content: str) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    fp = report_dir / name
    with open(fp, "w", encoding="utf-8") as f:
        f.write(content)
    _log(f"report written: {fp}")


def _count_nonempty_lines(path: Path) -> int:
    count = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _download_finephrase(target_path: Path, cap: int) -> Tuple[int, int]:
    from datasets import load_dataset

    if cap <= 0:
        raise ValueError("sample cap must be positive")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 0:
        line_count = _count_nonempty_lines(target_path)
        size = target_path.stat().st_size
        if line_count >= cap:
            _log(f"dataset already present: {target_path} ({line_count} lines, {size} bytes)")
            return size, line_count
        _log(f"cached dataset is incomplete: {target_path} ({line_count}/{cap} lines), rebuilding")

    tmp = target_path.with_suffix(".tmp.jsonl")
    if tmp.exists():
        tmp.unlink()

    ds = load_dataset("HuggingFaceFW/finephrase", "faq", split="train", streaming=True)
    written = 0
    try:
        with open(tmp, "w", encoding="utf-8") as f_out:
            for row in ds:
                text = None
                if isinstance(row, dict):
                    for key in ("text", "content", "sentence", "article"):
                        val = row.get(key)
                        if isinstance(val, str) and val.strip():
                            text = val.strip()
                            break
                if text and len(text) > 20:
                    f_out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    written += 1
                    if written >= cap:
                        break
            f_out.flush()
            os.fsync(f_out.fileno())
        if written < cap:
            raise RuntimeError(f"dataset ended after {written} usable samples, requested {cap}")
        tmp.replace(target_path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    size = target_path.stat().st_size
    _log(f"downloaded {written} samples, {size} bytes -> {target_path}")
    return size, written


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=image,
    cpu=(2.0, 8.0),
    memory=(4096, 16384),
    timeout=CPU_TIMEOUT_SEC,
    volumes={
        str(DATA_MOUNT_PATH): data_volume,
        str(REPORT_MOUNT_PATH): report_volume,
        str(BUILD_MOUNT_PATH): build_volume,
    },
)
def prepare_cpu(run_id: int) -> Dict[str, Any]:
    project_dir = str(PROJECT_MOUNT_PATH)
    env = os.environ.copy()

    report_dir = REPORT_MOUNT_PATH / f"run_{run_id}"
    report_dir.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {
        "run_id": run_id,
        "report_dir": str(report_dir),
        "pinned_futhark_version": PINS["FUTHARK_VERSION"],
        "pinned_futhark_sha256": PINS["FUTHARK_SHA256"],
        "pinned_zig_version": PINS["ZIG_VERSION"],
        "phases": {},
    }

    _log("=" * 70)
    _log(f"CPU PREPARE PHASE run_id={run_id}")
    _log("=" * 70)

    _, zig_version_out, _ = _run(["zig", "version"], cwd=project_dir, env=env)
    result["zig_version"] = zig_version_out.strip().splitlines()[-1].strip()

    _, futhark_version_out, _ = _run(["futhark", "--version"], cwd=project_dir, env=env)
    futhark_version_line = futhark_version_out.strip().splitlines()[-1].strip()
    result["futhark_version"] = futhark_version_line
    parts = futhark_version_line.split()
    if len(parts) < 2 or parts[0] != "Futhark" or parts[1] != PINS["FUTHARK_VERSION"]:
        raise SystemExit(
            f"pinned toolchain violation: expected 'Futhark {PINS['FUTHARK_VERSION']}', got '{futhark_version_line}'"
        )

    _log("=" * 70)
    _log("PHASE A: CPU-target build + generated-futhark interface tests")
    _log("=" * 70)
    t0 = time.time()
    rc_a, out_a, _ = _run(
        ["zig", "build"],
        cwd=project_dir,
        env=env,
        check=False,
        timeout=3600,
    )
    result["phases"]["A_cpu_build"] = {
        "returncode": rc_a,
        "duration_s": round(time.time() - t0, 2),
    }
    _write_report(report_dir, "phase_a_cpu_build.log", out_a)
    if rc_a != 0:
        raise SystemExit(f"CPU build failed rc={rc_a}")

    t0 = time.time()
    rc_it, out_it, _ = _run(
        ["zig", "build", "test-graph-interface", "-Doptimize=ReleaseSafe"],
        cwd=project_dir,
        env=env,
        check=False,
        timeout=3600,
    )
    result["phases"]["A_graph_interface_tests"] = {
        "returncode": rc_it,
        "duration_s": round(time.time() - t0, 2),
    }
    _write_report(report_dir, "phase_a_graph_interface_tests.log", out_it)
    if rc_it != 0 or "All " not in out_it or " tests passed" not in out_it:
        raise SystemExit("generated-futhark interface tests failed (rc or pass marker missing)")

    _log("=" * 70)
    _log("PHASE B: GPU-target build (-Dgpu=true)")
    _log("=" * 70)
    t0 = time.time()
    rc_b, out_b, _ = _run(
        ["zig", "build", "-Dgpu=true", "-Doptimize=ReleaseSafe"],
        cwd=project_dir,
        env=env,
        check=False,
        timeout=3600,
    )
    result["phases"]["B_gpu_build"] = {
        "returncode": rc_b,
        "duration_s": round(time.time() - t0, 2),
    }
    _write_report(report_dir, "phase_b_gpu_build.log", out_b)

    manifest_path = Path(project_dir) / "zig-out" / "generated" / "main_gpu.manifest.json"
    manifest: Optional[Dict[str, Any]] = None
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = None
    result["generated_manifest"] = manifest
    if manifest is None or manifest.get("futhark_version") != PINS["FUTHARK_VERSION"]:
        raise SystemExit(
            f"generated main_gpu manifest missing or built with unexpected futhark: {manifest_path}"
        )
    result["generated_header_sha256"] = manifest.get("header_sha256")

    inference_bin = Path(project_dir) / "zig-out" / "bin" / "jaide-inference-server"
    distributed_bin = Path(project_dir) / "zig-out" / "bin" / "jaide-distributed-futhark"
    graph_gpu_test_bin = Path(project_dir) / "zig-out" / "bin" / "jaide-graph-gpu-test"

    build_target_dir = BUILD_MOUNT_PATH / f"run_{run_id}"
    build_target_dir.mkdir(parents=True, exist_ok=True)

    for source, key in (
        (distributed_bin, "distributed_binary_present"),
        (inference_bin, "inference_binary_present"),
        (graph_gpu_test_bin, "graph_gpu_test_binary_present"),
    ):
        if source.exists():
            target = build_target_dir / source.name
            shutil.copy2(str(source), str(target))
            os.chmod(str(target), 0o755)
            result[key] = True
            result[f"{key.removesuffix('_present')}_sha256"] = _sha256_file(target)
        else:
            result[key] = False
            _log(f"WARN: binary NOT built at {source}")

    if not result.get("graph_gpu_test_binary_present"):
        raise SystemExit("jaide-graph-gpu-test binary missing after GPU build")

    _log("=" * 70)
    _log(f"PHASE C-prep: dataset download ({SAMPLE_CAP} samples)")
    _log("=" * 70)
    dataset_dir = DATA_MOUNT_PATH / "dataset"
    dataset_path = dataset_dir / "finephrase_bench.jsonl"
    try:
        t0 = time.time()
        size, sample_count = _download_finephrase(dataset_path, SAMPLE_CAP)
        result["phases"]["C_prep_dataset"] = {
            "duration_s": round(time.time() - t0, 2),
            "sample_count": sample_count,
            "dataset_bytes": size,
            "dataset_path": str(dataset_path),
        }
    except Exception as exc:
        _log(f"dataset download failed: {exc}")
        result["phases"]["C_prep_dataset"] = {"error": str(exc)}

    data_volume.commit()
    build_volume.commit()
    report_volume.commit()

    _log("=" * 70)
    _log("CPU PREPARE PHASE DONE")
    _log("=" * 70)

    return result


_STAGE_RECORD_RE = re.compile(
    r"^GRAPH_STAGE_RECORD rank=\d+ stage=([a-z_0-9]+) completed=(true|false) duration_ms=([0-9.]+)$"
)
_CONTRACT_RE = re.compile(
    r"^GRAPH_CONTRACT rank=\d+ nodes=(\d+) edge_slots=(\d+) valid_edges=(\d+) sentinel_edges=(\d+)$"
)
_COMMIT_RE = re.compile(
    r"^GRAPH_COMMIT rank=\d+ nodes=(\d+) active_cores=(\d+) local_edges=(\d+) cross_partition_edges=(\d+) total_ms=([0-9.]+)$"
)
_COORD_RE = re.compile(r"GPU coordinator initialized \(mode=([a-z_]+), nccl_initialized=(true|false)\)")

EXPECTED_GRAPH_STAGES = [
    "sample_hashing",
    "accel_context_validation",
    "futhark_input_creation",
    "futhark_entry_invocation",
    "futhark_synchronization",
    "futhark_output_validation_hashes",
    "futhark_output_validation_re_a",
    "futhark_output_validation_im_a",
    "futhark_output_validation_re_b",
    "futhark_output_validation_im_b",
    "futhark_output_validation_edge_srcs",
    "futhark_output_validation_edge_tgts",
    "output_shape_validation",
    "futhark_host_buffer_allocation",
    "futhark_download_hashes",
    "futhark_download_re_a",
    "futhark_download_im_a",
    "futhark_download_re_b",
    "futhark_download_im_b",
    "futhark_download_edge_srcs",
    "futhark_download_edge_tgts",
    "graph_import",
    "graph_integrity_validation",
    "signal_propagation",
    "relational_graph_distribution",
    "graph_commit",
    "distributed_synchronization",
]


def _assert_training_output(out: str, sample_count: int) -> Dict[str, Any]:
    failures: List[str] = []
    checks: List[Dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}".rstrip(": "))

    check("no_generic_nullpointer_escape", "error.NullPointer" not in out and "error: NullPointer" not in out,
          "generic error.NullPointer escaped the graph pipeline")
    check("no_stage_failure", "GRAPH_STAGE_FAILURE" not in out,
          "a named graph stage failed")

    stage_lines: Dict[str, Dict[str, Any]] = {}
    for line in out.splitlines():
        m = _STAGE_RECORD_RE.match(line.strip())
        if m:
            stage_lines[m.group(1)] = {
                "completed": m.group(2) == "true",
                "duration_ms": float(m.group(3)),
            }
    missing_stages = [s for s in EXPECTED_GRAPH_STAGES if s not in stage_lines]
    incomplete_stages = [s for s in EXPECTED_GRAPH_STAGES if s in stage_lines and not stage_lines[s]["completed"]]
    check("no_skipped_stage", not missing_stages, f"missing stages: {missing_stages}" if missing_stages else "")
    check("all_stages_completed", not incomplete_stages,
          f"incomplete stages: {incomplete_stages}" if incomplete_stages else "")

    contract = None
    for line in out.splitlines():
        m = _CONTRACT_RE.match(line.strip())
        if m:
            contract = {
                "nodes": int(m.group(1)),
                "edge_slots": int(m.group(2)),
                "valid_edges": int(m.group(3)),
                "sentinel_edges": int(m.group(4)),
            }
    expected_nodes = min(sample_count, SAMPLE_CAP)
    check("graph_contract_present", contract is not None, "GRAPH_CONTRACT marker missing")
    if contract is not None:
        check("graph_node_count_matches_samples", contract["nodes"] == expected_nodes,
              f"nodes={contract['nodes']} expected={expected_nodes}")
        check("graph_edge_slots_triple_nodes", contract["edge_slots"] == EDGE_SLOTS_PER_NODE * contract["nodes"],
              f"edge_slots={contract['edge_slots']} expected={EDGE_SLOTS_PER_NODE * contract['nodes']}")
        expected_valid = max(0, EDGE_SLOTS_PER_NODE * expected_nodes - GRAPH_SENTINEL_COUNT)
        check("graph_valid_edge_count", contract["valid_edges"] == expected_valid,
              f"valid_edges={contract['valid_edges']} expected={expected_valid}")
        check("graph_sentinel_count", contract["sentinel_edges"] == GRAPH_SENTINEL_COUNT,
              f"sentinel_edges={contract['sentinel_edges']} expected={GRAPH_SENTINEL_COUNT}")

    commit = None
    for line in out.splitlines():
        m = _COMMIT_RE.match(line.strip())
        if m:
            commit = {
                "nodes": int(m.group(1)),
                "active_cores": int(m.group(2)),
                "local_edges": int(m.group(3)),
                "cross_partition_edges": int(m.group(4)),
                "total_ms": float(m.group(5)),
            }
    check("graph_commit_present", commit is not None, "GRAPH_COMMIT marker missing")
    if commit is not None:
        check("graph_commit_nodes", commit["nodes"] == expected_nodes,
              f"commit nodes={commit['nodes']} expected={expected_nodes}")
        check("graph_commit_active_cores", commit["active_cores"] >= 1,
              f"active_cores={commit['active_cores']}")
        if contract is not None:
            check("graph_edge_conservation",
                  commit["local_edges"] + commit["cross_partition_edges"] == contract["valid_edges"],
                  f"local={commit['local_edges']} cross={commit['cross_partition_edges']} valid={contract['valid_edges']}")

    coordinator = None
    for line in out.splitlines():
        m = _COORD_RE.search(line)
        if m:
            coordinator = {"mode": m.group(1), "nccl_initialized": m.group(2) == "true"}
    check("coordinator_mode_report", coordinator is not None, "coordinator mode line missing")
    check("single_gpu_skips_nccl",
          "Single-GPU mode: skipping NCCL ID exchange and communicator initialization" in out,
          "single-GPU skip message missing")
    check("no_single_gpu_nccl_init",
          coordinator is not None and coordinator["nccl_initialized"] is False,
          f"nccl_initialized={coordinator['nccl_initialized'] if coordinator else 'unknown'}")
    check("no_nccl_id_exchange", "NCCL ID exchange path" not in out,
          "NCCL ID exchange happened in single-GPU run")
    check("probes_gpu_backend", "Knowledge graph construction: encoding" in out and "(GPU)" in out,
          "graph construction did not start on GPU path")

    training_began = "TRAINING_BEGIN" in out
    check("training_began_after_graph", training_began, "TRAINING_BEGIN marker missing")

    loss_steps = 0
    for line in out.splitlines():
        if "[Step " in line and "Loss:" in line:
            loss_steps += 1
    check("training_steps_progressed", training_began and loss_steps > 0,
          f"loss step lines={loss_steps}")

    return {
        "checks": checks,
        "failures": failures,
        "stage_records": stage_lines,
        "graph_contract": contract,
        "graph_commit": commit,
        "coordinator": coordinator,
        "training_began": training_began,
        "loss_step_lines": loss_steps,
    }


@app.function(
    image=image,
    gpu=GPU_SPEC,
    cpu=(2.0, 8.0),
    memory=(65536, 196608),
    timeout=TIMEOUT_SEC,
    volumes={
        str(DATA_MOUNT_PATH): data_volume,
        str(CHECKPOINT_MOUNT_PATH): checkpoint_volume,
        str(REPORT_MOUNT_PATH): report_volume,
        str(BUILD_MOUNT_PATH): build_volume,
    },
)
def run_gpu_train_and_infer(
    run_id: int,
    prep_result: Dict[str, Any],
) -> Dict[str, Any]:
    project_dir = str(PROJECT_MOUNT_PATH)
    env = os.environ.copy()

    build_volume.reload()
    data_volume.reload()

    report_dir = REPORT_MOUNT_PATH / f"run_{run_id}"
    report_dir.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {
        "run_id": run_id,
        "gpu_spec": GPU_SPEC,
        "model_dim": MODEL_DIM,
        "num_layers": NUM_LAYERS,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "sample_cap": SAMPLE_CAP,
        "max_seq_len": MAX_SEQ_LEN,
        "learning_rate": LEARNING_RATE,
        "reasoning_cycles": REASONING_CYCLES,
        "relational_pass_interval": RELATIONAL_PASS_INTERVAL,
        "futhark_version": prep_result.get("futhark_version"),
        "generated_header_sha256": prep_result.get("generated_header_sha256"),
        "phases": {},
    }

    _log("=" * 70)
    _log(f"GPU PHASE START gpu={GPU_SPEC} run_id={run_id}")
    _log("=" * 70)
    gpu_phase_start = time.time()

    _run(["nvidia-smi"], cwd=project_dir, env=env, check=False, timeout=30)
    _run(["lscpu"], cwd=project_dir, env=env, check=False, timeout=10)

    build_source_dir = BUILD_MOUNT_PATH / f"run_{run_id}"
    distributed_bin = Path("/tmp/jaide-distributed-futhark")
    inference_bin = Path("/tmp/jaide-inference-server")
    graph_gpu_test_bin = Path("/tmp/jaide-graph-gpu-test")

    for source, target in (
        (build_source_dir / "jaide-distributed-futhark", distributed_bin),
        (build_source_dir / "jaide-inference-server", inference_bin),
        (build_source_dir / "jaide-graph-gpu-test", graph_gpu_test_bin),
    ):
        if source.exists():
            shutil.copy2(str(source), str(target))
            os.chmod(str(target), 0o755)
            _log(f"staged binary: {target}")
        else:
            _log(f"ERROR: binary missing from {source}")

    dataset_meta = prep_result.get("phases", {}).get("C_prep_dataset", {})
    dataset_path = dataset_meta.get("dataset_path")
    sample_count = dataset_meta.get("sample_count", 0)

    if not graph_gpu_test_bin.exists():
        result["phases"]["B2_gpu_pipeline_test"] = {"error": "graph gpu test binary missing"}
        result["hard_failures"] = ["graph_gpu_test_binary_missing"]
    else:
        _log("=" * 70)
        _log("PHASE B2: GPU GRAPH PIPELINE TEST (contract, coordinator, 50000-node graph)")
        _log("=" * 70)
        t0 = time.time()
        rc_gt, out_gt, _ = _run(
            [str(graph_gpu_test_bin)],
            cwd=project_dir,
            env=env,
            check=False,
            timeout=7200,
        )
        gt_failures: List[str] = []
        if rc_gt != 0:
            gt_failures.append(f"graph gpu test exit code {rc_gt}")
        if "GRAPH_GPU_TEST_FAIL" in out_gt:
            gt_failures.append("GRAPH_GPU_TEST_FAIL marker present")
        if "GRAPH_GPU_TEST PASS" not in out_gt:
            gt_failures.append("GRAPH_GPU_TEST PASS marker missing")
        if "GRAPH_GPU_TEST_COORDINATOR mode=single_gpu nccl_initialized=false" not in out_gt:
            gt_failures.append("single-GPU coordinator did not avoid NCCL")
        gt_stages = [
            line.split("name=")[1].split(" ")[0]
            for line in out_gt.splitlines()
            if line.startswith("GRAPH_GPU_TEST_STAGE")
        ]
        for required_stage in (
            "coordinator_single_gpu",
            "negative_input_checks",
            "cuda_context",
            "encode_size_1",
            "propagate_50000",
            "distribute_50000",
            "encode_size_50000",
        ):
            if required_stage not in gt_stages:
                gt_failures.append(f"missing gpu test stage: {required_stage}")
        result["phases"]["B2_gpu_pipeline_test"] = {
            "returncode": rc_gt,
            "duration_s": round(time.time() - t0, 2),
            "stages_ok": gt_stages,
            "failures": gt_failures,
        }
        _write_report(report_dir, "phase_b2_gpu_pipeline_test.log", out_gt)
        if gt_failures:
            result["hard_failures"] = [f"gpu_pipeline_test: {f}" for f in gt_failures]
            report_volume.commit()
            return result

    if not distributed_bin.exists():
        result["phases"]["C_training_convergence"] = {"skipped": "distributed binary missing"}
        result["hard_failures"] = result.get("hard_failures", []) + ["distributed_binary_missing"]
    elif not dataset_path or sample_count <= 0:
        result["phases"]["C_training_convergence"] = {"skipped": "dataset not prepared"}
        result["hard_failures"] = result.get("hard_failures", []) + ["dataset_not_prepared"]
    else:
        _log("=" * 70)
        _log(f"PHASE C: TRAINING ({sample_count} samples, {EPOCHS} epochs, dim={MODEL_DIM})")
        _log("=" * 70)

        train_env = env.copy()
        train_env["WORLD_SIZE"] = "1"
        train_env["RANK"] = "0"
        train_env["JAIDE_EPOCHS"] = str(EPOCHS)
        train_env["JAIDE_DATASET"] = str(dataset_path)
        train_env["JAIDE_MODEL_DIM"] = str(MODEL_DIM)
        train_env["JAIDE_LAYERS"] = str(NUM_LAYERS)
        train_env["JAIDE_BATCH_SIZE"] = str(BATCH_SIZE)
        train_env["JAIDE_NCCL_ID_PATH"] = "/tmp/jaide_nccl_id"
        train_env["JAIDE_TOTAL_SAMPLES"] = str(sample_count)
        train_env["JAIDE_MAX_SAMPLES"] = str(min(sample_count, SAMPLE_CAP))
        train_env["JAIDE_MAX_SEQ_LEN"] = str(MAX_SEQ_LEN)
        train_env["JAIDE_LEARNING_RATE"] = LEARNING_RATE
        train_env["JAIDE_REASONING_CYCLES"] = str(REASONING_CYCLES)
        train_env["JAIDE_RELATIONAL_PASS_INTERVAL"] = str(RELATIONAL_PASS_INTERVAL)
        vocab_file = Path("/checkpoints/tokenizer.vocab")
        if vocab_file.is_file() and vocab_file.stat().st_size > 0:
            train_env["JAIDE_VOCAB_READY"] = "1"
            _log(f"existing vocab found at {vocab_file} ({vocab_file.stat().st_size} bytes), reusing trained BPE")
        else:
            train_env.pop("JAIDE_VOCAB_READY", None)
            _log(f"no valid vocab at {vocab_file}, BPE training will run on rank 0")

        t0 = time.time()
        rc_c, out_c, _ = _run(
            [str(distributed_bin)],
            cwd=project_dir,
            env=train_env,
            check=False,
            timeout=72000,
        )
        phase_c_duration = time.time() - t0

        loss_curve: List[Tuple[int, float]] = []
        epoch_metrics: List[Dict[str, Any]] = []
        for line in out_c.splitlines():
            if "[Step " in line and "Loss:" in line:
                try:
                    s_part = line.split("[Step ")[1].split("]")[0].strip()
                    l_part = line.split("Loss:")[1].strip().split()[0]
                    loss_curve.append((int(s_part), float(l_part)))
                except (ValueError, IndexError):
                    pass
            if line.startswith("[Epoch "):
                try:
                    after_bracket = line.split("]", 1)[1]
                    loss_str = after_bracket.split("Loss:")[1].split("|")[0].strip()
                    time_str = after_bracket.split("Time:")[1].strip().rstrip("s")
                    epoch_metrics.append({
                        "loss": float(loss_str),
                        "time_s": float(time_str),
                    })
                except (ValueError, IndexError):
                    pass

        metrics_path = Path("/checkpoints/training_metrics.json")
        training_metrics_json: Optional[Dict[str, Any]] = None
        if metrics_path.exists():
            try:
                training_metrics_json = json.loads(metrics_path.read_text(encoding="utf-8"))
                _write_report(report_dir, "training_metrics.json", metrics_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass

        audit = _assert_training_output(out_c, sample_count)

        if rc_c != 0:
            audit["failures"].append(f"training process exited with code {rc_c}")
            audit["checks"].append({"name": "zero_exit_code", "ok": False, "detail": str(rc_c)})

        nccl_id_path = Path("/tmp/jaide_nccl_id")
        nccl_ready_path = Path("/tmp/jaide_nccl_id.ready")
        nccl_artifacts_created = nccl_id_path.exists() or nccl_ready_path.exists()
        if nccl_artifacts_created:
            audit["failures"].append("NCCL ID exchange files were created in a single-GPU run")
            audit["checks"].append({"name": "no_single_gpu_nccl_files", "ok": False,
                                    "detail": str([str(nccl_id_path), str(nccl_ready_path)])})

        result["phases"]["C_training_convergence"] = {
            "returncode": rc_c,
            "duration_s": round(phase_c_duration, 2),
            "sample_count": sample_count,
            "loss_curve_length": len(loss_curve),
            "first_loss": loss_curve[0][1] if loss_curve else None,
            "last_loss": loss_curve[-1][1] if loss_curve else None,
            "epoch_metrics": epoch_metrics,
            "training_metrics_json": training_metrics_json,
            "training_began": audit["training_began"],
            "stage_records": audit["stage_records"],
            "graph_contract": audit["graph_contract"],
            "graph_commit": audit["graph_commit"],
            "coordinator": audit["coordinator"],
            "pipeline_checks": audit["checks"],
            "pipeline_failures": audit["failures"],
            "converged": (
                len(loss_curve) >= 2 and loss_curve[-1][1] < loss_curve[0][1]
            ) if loss_curve else False,
        }
        _write_report(report_dir, "phase_c_training.log", out_c)
        _write_report(
            report_dir,
            "phase_c_loss_curve.jsonl",
            "\n".join(json.dumps({"step": s, "loss": l}) for s, l in loss_curve),
        )
        checkpoint_volume.commit()
        if audit["failures"]:
            result["hard_failures"] = result.get("hard_failures", []) + [
                f"training_pipeline: {f}" for f in audit["failures"]
            ]

    if not inference_bin.exists():
        result["phases"]["D_inference"] = {"skipped": "inference binary missing"}
    elif result.get("hard_failures"):
        result["phases"]["D_inference"] = {"skipped": "hard failures in earlier phases"}
    else:
        _log("=" * 70)
        _log("PHASE D: INFERENCE SERVER SMOKE TEST")
        _log("=" * 70)
        checkpoints_root = Path("/checkpoints")
        model_candidates = sorted(checkpoints_root.rglob("model.ckpt"), reverse=True)
        model_path = str(model_candidates[0]) if model_candidates else None
        _log(f"model_path candidate: {model_path}")

        inf_env = env.copy()
        if model_path:
            inf_env["JAIDE_MODEL_PATH"] = model_path

        srv_log_path = report_dir / "phase_d_server.log"
        srv_f = open(srv_log_path, "w")
        srv_proc = subprocess.Popen(
            [str(inference_bin), "--port", "8080", "--host", "127.0.0.1"],
            cwd=project_dir,
            env=inf_env,
            stdout=srv_f,
            stderr=subprocess.STDOUT,
        )

        try:
            server_up = False
            health_json = ""
            for _ in range(40):
                time.sleep(0.5)
                rc_h, out_h, _ = _run(
                    [
                        "curl",
                        "-sS",
                        "-o",
                        "/tmp/health.json",
                        "-w",
                        "%{http_code}",
                        "http://127.0.0.1:8080/v1/health",
                    ],
                    cwd=project_dir,
                    env=inf_env,
                    check=False,
                    timeout=10,
                )
                if "200" in out_h:
                    server_up = True
                    if Path("/tmp/health.json").exists():
                        health_json = Path("/tmp/health.json").read_text(
                            encoding="utf-8", errors="replace"
                        )
                    break

            if not server_up:
                result["phases"]["D_inference"] = {
                    "error": "health endpoint never responded 200",
                    "server_up": False,
                }
            else:
                _log(f"health OK: {health_json}")

                prompt = "The reversible sparse flow model demonstrates"
                req_body = json.dumps({"text": prompt, "max_tokens": 20})
                t0 = time.time()
                rc_i, out_i, _ = _run(
                    [
                        "curl",
                        "-sS",
                        "-X",
                        "POST",
                        "-H",
                        "Content-Type: application/json",
                        "-d",
                        req_body,
                        "http://127.0.0.1:8080/v1/inference",
                    ],
                    cwd=project_dir,
                    env=inf_env,
                    check=False,
                    timeout=60,
                )
                inference_duration = time.time() - t0

                parsed = None
                try:
                    parsed = json.loads(out_i)
                except Exception:
                    pass

                result["phases"]["D_inference"] = {
                    "returncode": rc_i,
                    "duration_s": round(inference_duration, 2),
                    "health": health_json,
                    "prompt": prompt,
                    "response_body": out_i,
                    "response_parsed": parsed,
                    "server_up": True,
                    "model_path": model_path,
                }
                _write_report(report_dir, "phase_d_inference.log", out_i)
        finally:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
            srv_f.close()

    gpu_phase_duration = time.time() - gpu_phase_start
    result["gpu_phase_duration_s"] = round(gpu_phase_duration, 2)
    _log("=" * 70)
    _log(f"GPU PHASE END duration={gpu_phase_duration:.2f}s")
    _log("=" * 70)

    summary_json = json.dumps(result, indent=2, default=str)
    _write_report(report_dir, "gpu_phase_summary.json", summary_json)
    report_volume.commit()

    return result


@app.local_entrypoint()
def main():
    if MODEL_DIM <= 0 or MODEL_DIM % 2 != 0:
        raise ValueError("JAIDE_BENCH_MODEL_DIM must be a positive even integer")
    if NUM_LAYERS <= 0:
        raise ValueError("JAIDE_BENCH_LAYERS must be positive")
    if BATCH_SIZE <= 0:
        raise ValueError("JAIDE_BENCH_BATCH must be positive")
    if EPOCHS <= 0:
        raise ValueError("JAIDE_BENCH_EPOCHS must be positive")
    if SAMPLE_CAP <= 0:
        raise ValueError("JAIDE_BENCH_SAMPLE_CAP must be positive")
    if MAX_SEQ_LEN <= 0:
        raise ValueError("JAIDE_BENCH_MAX_SEQ_LEN must be positive")
    if REASONING_CYCLES <= 0:
        raise ValueError("JAIDE_BENCH_REASONING_CYCLES must be positive")
    if RELATIONAL_PASS_INTERVAL <= 0:
        raise ValueError("JAIDE_BENCH_RELATIONAL_PASS_INTERVAL must be positive")
    learning_rate_value = float(LEARNING_RATE)
    if not learning_rate_value > 0.0 or not learning_rate_value < float("inf"):
        raise ValueError("JAIDE_BENCH_LR must be finite and positive")
    run_id = int(time.time())
    _log(f"launching run_id={run_id}")
    _log(f"pinned toolchain: Zig {PINS['ZIG_VERSION']}, Futhark {PINS['FUTHARK_VERSION']} (sha256 {PINS['FUTHARK_SHA256']})")

    _log("STEP 1: prepare_cpu")
    prep_result = prepare_cpu.remote(run_id)
    print("\n" + "=" * 70)
    print("CPU PREPARE RESULT")
    print("=" * 70)
    print(json.dumps(prep_result, indent=2, default=str))

    aborts: List[str] = []
    for key in ("distributed_binary_present", "inference_binary_present", "graph_gpu_test_binary_present"):
        if not prep_result.get(key):
            aborts.append(f"{key}=false")
    dataset_ok = prep_result.get("phases", {}).get("C_prep_dataset", {}).get("sample_count", 0) > 0
    if not dataset_ok:
        aborts.append("dataset not prepared")
    if aborts:
        print("\n" + "=" * 70)
        print(f"ABORT: {aborts}")
        print("=" * 70)
        sys.exit(1)

    _log("STEP 2: run_gpu_train_and_infer")
    gpu_result = run_gpu_train_and_infer.remote(run_id, prep_result)
    print("\n" + "=" * 70)
    print("GPU PHASE RESULT")
    print("=" * 70)
    print(json.dumps(gpu_result, indent=2, default=str))

    final = {
        "run_id": run_id,
        "cpu_phase": prep_result,
        "gpu_phase": gpu_result,
    }
    print("\n" + "=" * 70)
    print("FINAL RESULT")
    print("=" * 70)
    print(json.dumps(final, indent=2, default=str))

    hard_failures = gpu_result.get("hard_failures") or []
    training_failures = gpu_result.get("phases", {}).get("C_training_convergence", {}).get("pipeline_failures") or []
    if hard_failures or training_failures:
        print("\n" + "=" * 70)
        print("VERDICT: FAIL")
        for failure in list(hard_failures) + list(training_failures):
            print(f"  - {failure}")
        print("=" * 70)
        sys.exit(1)
    print("\n" + "=" * 70)
    print("VERDICT: PASS")
    print("=" * 70)
