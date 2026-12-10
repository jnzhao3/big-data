"""Relabel literal Codex labels inside harness functions without editing the harness files.

relabel(module, name, replacements) reads the function's source, applies each (old, new, count) replacement after
asserting that `old` occurs exactly `count` times, and executes the result in the module's own namespace, so the
module's other functions call the relabelled version. Nothing is written to disk.
"""
from __future__ import annotations

import inspect


def relabel(module, name, replacements):
    source = inspect.getsource(getattr(module, name))
    for old, new, count in replacements:
        found = source.count(old)
        if found != count:
            raise SystemExit(f"{module.__name__}.{name}: expected {count} x {old!r}, found {found}; refusing")
        source = source.replace(old, new)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return getattr(module, name)
