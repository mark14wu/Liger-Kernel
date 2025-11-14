import os
import random
import importlib
import time

try:
    import torch
except ImportError:  # pragma: no cover - torch is required at runtime but keep import safe
    torch = None

from triton.runtime.cache import FileCacheManager


class LigerTritonFileCacheManager(FileCacheManager):
    def put(self, data, filename, binary=True) -> str:
        if not self.cache_dir:
            raise RuntimeError("Could not create or locate cache dir")
        binary = isinstance(data, bytes)
        if not binary:
            data = str(data)
        assert self.lock_path is not None
        filepath = self._make_path(filename)
        # Random ID to avoid any collisions
        rnd_id = random.randint(0, 1000000)
        # we use the PID incase a bunch of these around so we can see what PID made it
        pid = os.getpid()
        # use temp dir to be robust against program interruptions
        temp_dir = os.path.join(self.cache_dir, f"tmp.pid_{pid}_{rnd_id}")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, filename)

        mode = "wb" if binary else "w"
        with open(temp_path, mode) as f:
            f.write(data)
        # Replace is guaranteed to be atomic on POSIX systems if it succeeds
        # so filepath cannot see a partial write
        os.replace(temp_path, filepath)
        os.removedirs(temp_dir)
        return filepath


def apply_liger_triton_cache_manager():
    """
    Experimental feature to get around transient FileNotFoundError in triton compilation.
    For more details please see https://github.com/triton-lang/triton/pull/4295
    """
    os.environ["TRITON_CACHE_MANAGER"] = (
        "liger_kernel.triton.monkey_patch:LigerTritonFileCacheManager"
    )

_LAUNCH_TIMING_STATE_KEY = "_liger_launch_timing_state"
_launch_hooks_enabled = False


def _torch_cuda_ready():
    global torch
    if torch is None:
        try:
            torch = importlib.import_module("torch")
        except ImportError:
            return False
    return torch.cuda.is_available()


def _resolve_stream(stream_handle):
    if not _torch_cuda_ready():
        return None
    if stream_handle is None:
        return torch.cuda.current_stream()
    external_stream_ctor = getattr(torch.cuda, "ExternalStream", None)
    if external_stream_ctor is None:
        return torch.cuda.current_stream()
    try:
        return external_stream_ctor(stream_handle)
    except (TypeError, RuntimeError):
        return torch.cuda.current_stream()


def _delay_launch_on_stream(stream):
    if not _torch_cuda_ready():
        return
    if stream is None:
        torch.cuda._sleep(1_000_000)
        return
    try:
        with torch.cuda.stream(stream):
            torch.cuda._sleep(1_000_000)
    except RuntimeError:
        torch.cuda._sleep(1_000_000)


def _liger_launch_enter_hook(metadata):
    if metadata is None or not _torch_cuda_ready():
        return
    try:
        data = metadata.get()
    except AttributeError:
        return
    stream = _resolve_stream(data.get("stream"))
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    cpu_start = time.perf_counter_ns()
    start_event.record(stream)
    _delay_launch_on_stream(stream)
    data[_LAUNCH_TIMING_STATE_KEY] = {
        "stream": stream,
        "start_event": start_event,
        "end_event": end_event,
        "cpu_start": cpu_start,
    }


def _liger_launch_exit_hook(metadata):
    if metadata is None or not _torch_cuda_ready():
        return
    try:
        data = metadata.get()
    except AttributeError:
        return
    state = data.pop(_LAUNCH_TIMING_STATE_KEY, None)
    if not state:
        return
    stream = state["stream"]
    cpu_duration_ns = time.perf_counter_ns() - state["cpu_start"]
    state["end_event"].record(stream)
    state["end_event"].synchronize()
    gpu_time_ms = state["start_event"].elapsed_time(state["end_event"])
    kernel_name = data.get("name", "unknown_kernel")
    print(
        f"[liger][triton] kernel={kernel_name} cpu_launch_ms={cpu_duration_ns / 1e6:.3f} gpu_time_ms={gpu_time_ms:.3f}",
        flush=True,
    )


def enable_liger_triton_launch_timing():
    global _launch_hooks_enabled
    if _launch_hooks_enabled:
        return
    try:
        from triton import knobs
    except ImportError:
        return
    knobs.runtime.launch_enter_hook = _liger_launch_enter_hook
    knobs.runtime.launch_exit_hook = _liger_launch_exit_hook
    _launch_hooks_enabled = True


try:
    enable_liger_triton_launch_timing()
except Exception:
    # Instrumentation should be best effort and never block import
    pass
