# Trimmed for this repository. The upstream file also imports
# ``create_model_and_transforms`` from ``.src.factory``, which needs open_clip; only the
# model code that OpenTSLM's Flamingo variant uses is vendored here (see ../NOTICE.txt).
from .src.flamingo import Flamingo

__all__ = ["Flamingo"]
