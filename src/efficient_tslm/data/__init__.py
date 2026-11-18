"""Data tools; training dependencies are loaded only when their exports are used."""
from importlib import import_module

__all__ = ['EngineMTQADataset', 'QAPair', 'collate', 'read_pairs', 'read_rows', 'wavelet_denoise']


def __getattr__(name):
    if name in __all__:
        module = 'denoise' if name == 'wavelet_denoise' else 'enginemt'
        value = getattr(import_module(f'{__name__}.{module}'), name)
        globals()[name] = value
        return value
    raise AttributeError(name)
