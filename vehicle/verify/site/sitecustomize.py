"""Loaded by every Python started through vehicle/verify/abcrown-python (it is on PYTHONPATH).

Applies certltl.lirpa_patches (sound log-space LSE softmax bounds for auto_LiRPA; without them auto_LiRPA's
softmax IBP and lse-CROWN bounds are unsound on MiniT5) as soon as auto_LiRPA's softmax operator is imported,
so alpha-beta-CROWN runs with the patched operator without any change to its sources. Prints one line to
stderr when the patch is applied, so every alpha-beta-CROWN log shows it.
"""

import importlib.abc
import importlib.util
import sys

_TARGET = "auto_LiRPA.operators.softmax"


class _PatchAfterImport(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)  # find the real module with the other finders
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            import certltl.lirpa_patches as p  # replaces BoundSoftmax's bound methods
            assert module.BoundSoftmax.interval_propagate is p._interval_propagate
            print(f"[vehicle/verify] certltl.lirpa_patches applied to {module.__file__}", file=sys.stderr,
                  flush=True)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _PatchAfterImport())
