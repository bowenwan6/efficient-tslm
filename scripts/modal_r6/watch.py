"""Monitor a single deployed R6 call independently of the laptop."""

import time

import modal

app = modal.App("efficient-tslm-r6-overnight")
state = modal.Dict.from_name("efficient-tslm-r6-overnight", create_if_missing=True)


@app.function(image=modal.Image.debian_slim(python_version="3.12"), cpu=0.125, memory=256,
              timeout=16 * 3600, max_containers=1, retries=1)
def watch(run_name, first_call_id, deadline):
    from modal import exception as exc

    key = first_call_id
    saved = state.get(key, {"call_id": first_call_id, "restarts": 0})
    call = modal.FunctionCall.from_id(saved["call_id"])
    pipeline = modal.Function.from_name("efficient-tslm-r6-a10", "pipeline", environment_name="main")

    def update(status, **details):
        record = {**saved, "status": status, "updated": time.time(), **details}
        state[key] = record
        print(record, flush=True)
        return record

    recoverable = (exc.InternalFailure, exc.FunctionTimeoutError, exc.ServiceError)
    update("watching")
    while time.time() < deadline:
        try:
            result = call.get(timeout=min(60, max(1, deadline - time.time())))
        except (TimeoutError, exc.TimeoutError, exc.ConnectionError):
            continue
        except recoverable as error:
            # Leave the last hour for evaluation and bound recovery by the original overnight window.
            minutes = int((deadline - time.time()) // 60) - 60
            if saved["restarts"] >= 2 or minutes < 10:
                return update("recovery budget exhausted", reason=type(error).__name__)
            call = pipeline.spawn(run_name, min(minutes, 1260))
            saved = {"call_id": call.object_id, "restarts": saved["restarts"] + 1}
            update("resumed", reason=type(error).__name__)
        except Exception as error:
            # User cancellation, billing limits, and application errors need an explicit decision.
            return update("stopped", reason=type(error).__name__, detail=str(error)[:400])
        else:
            return update("finished", result=result)
    return update("overnight monitoring window ended")
