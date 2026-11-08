import math

import torch

from efficient_tslm.data.synthetic import simulation_sample
from efficient_tslm.profiling import run_steps


def test_run_steps_on_cpu(make_model):
    model = make_model()
    model.train()
    batch = [simulation_sample(2, 40, model.get_eos_token())]
    opt = torch.optim.AdamW([p for g in model.parameter_groups() for p in g["params"]], lr=1e-3)
    stats = run_steps(model, batch, opt, warmup=1, steps=2)
    assert stats.status == "ok" and stats.step_ms > 0 and math.isfinite(stats.last_loss)
