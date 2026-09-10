"""In-process task registry for long-running GPU-bound work.

Backed by a single-worker ThreadPoolExecutor so concurrent requests never touch the
GPU/singleton models (VoxCPM2, faster-whisper, pyannote in pipeline_lib.py) at once --
those aren't safe for concurrent use, and there's only one GPU anyway. This is the one
constraint carried over from the old Gradio UI, where Gradio's own queue happened to
serialize things for free.
"""

import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

ProgressCallback = Callable[[float, str], None]

_executor = ThreadPoolExecutor(max_workers=1)
_tasks: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


def submit(fn: Callable[[ProgressCallback], Any]) -> str:
    """Submit work to the single-worker queue. `fn` receives a progress_cb(fraction, desc)
    it may call zero or more times (or ignore, for work with no meaningful progress) and
    must return a JSON-serializable result -- callers are responsible for converting any
    raw audio/numpy output into a saved file + URL before returning.

    Example:
        task_id = tasks.submit(lambda progress_cb: {
            "language": ...,
            "rows": transcribe_to_segments(video_path, progress_cb=progress_cb)[1],
        })
    """
    task_id = str(uuid.uuid4())
    with _lock:
        _tasks[task_id] = {"status": "pending", "progress": 0.0, "desc": "", "result": None, "error": None}
    _executor.submit(_run, task_id, fn)
    return task_id


def get(task_id: str) -> dict[str, Any] | None:
    with _lock:
        task = _tasks.get(task_id)
        return dict(task) if task else None


def _run(task_id: str, fn: Callable[[ProgressCallback], Any]) -> None:
    with _lock:
        _tasks[task_id]["status"] = "running"

    def progress_cb(fraction: float, desc: str) -> None:
        with _lock:
            if task_id in _tasks:
                _tasks[task_id]["progress"] = fraction
                _tasks[task_id]["desc"] = desc

    try:
        result = fn(progress_cb)
        with _lock:
            _tasks[task_id]["status"] = "done"
            _tasks[task_id]["result"] = result
            _tasks[task_id]["progress"] = 1.0
    except Exception as e:
        traceback.print_exc()
        with _lock:
            _tasks[task_id]["status"] = "error"
            _tasks[task_id]["error"] = str(e)
