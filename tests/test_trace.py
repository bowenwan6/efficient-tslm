import json

from efficient_tslm.profiling.trace import summarize_trace


def test_trace_window_includes_latest_finish_across_streams(tmp_path):
    events = [
        {"ph": "X", "cat": "gpu_memcpy", "name": "copy", "ts": 6000, "dur": 1000, "tid": 2},
        {"ph": "X", "cat": "kernel", "name": "first", "ts": 1000, "dur": 2000, "tid": 1},
        {"ph": "X", "cat": "kernel", "name": "last", "ts": 5000, "dur": 6000, "tid": 1},
    ]
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}))

    summary = summarize_trace(path, steps=2)

    # 10 ms elapsed, including a 2 ms idle gap. The copy overlaps the last kernel.
    assert summary["window_ms_per_step"] == 5
    assert summary["gpu_busy_ms_per_step"] == 4
    assert summary["gpu_busy_share"] == 0.8
