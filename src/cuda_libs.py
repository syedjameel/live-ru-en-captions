"""Make pip-installed CUDA libraries loadable without LD_LIBRARY_PATH.

This box has the NVIDIA driver but no system CUDA toolkit, so cuBLAS/cuDNN come from
pip wheels under site-packages/nvidia/. CTranslate2 dlopen()s them by bare soname and
fails with "libcublas.so.12 is not found" unless the loader can find them.

Setting os.environ["LD_LIBRARY_PATH"] from Python does NOT fix this: glibc reads that
variable once, at process start, so mutating it after the fact changes nothing for
later dlopen() calls. The options are re-exec'ing ourselves or preloading the libraries
by absolute path. Preloading is cheaper and keeps the process tree simple -- once a
soname is loaded RTLD_GLOBAL, a later dlopen() of that same soname resolves to it.

Import this before ctranslate2/faster_whisper. Safe to import when CUDA is absent.
"""

import ctypes
import glob
import logging
import os
import site
import sys

log = logging.getLogger(__name__)

_loaded = False
loaded_count = 0  # how many were loaded by the first (real) preload() call


def _candidate_dirs() -> list[str]:
    roots = list(site.getsitepackages())
    if hasattr(site, "getusersitepackages"):
        roots.append(site.getusersitepackages())
    roots.append(os.path.join(sys.prefix, "lib", "python3.10", "site-packages"))
    dirs = []
    for root in roots:
        dirs.extend(glob.glob(os.path.join(root, "nvidia", "*", "lib")))
    return sorted(set(dirs))


def preload() -> int:
    """Load every pip-installed NVIDIA .so RTLD_GLOBAL. Returns how many loaded.

    Idempotent: later calls are no-ops and return 0. Read `loaded_count` for the real
    total, since by the time anything asks, importing asr/translate has already run this.
    """
    global _loaded, loaded_count
    if _loaded:
        return 0

    libs = []
    for d in _candidate_dirs():
        libs.extend(glob.glob(os.path.join(d, "*.so*")))
    if not libs:
        log.debug("no pip-installed nvidia libs found; assuming system CUDA")
        _loaded = True
        return 0

    # Libraries depend on each other (cublas needs cublasLt, cudnn needs its engines)
    # and we do not know the order. Loop until a pass loads nothing new.
    pending, count = list(libs), 0
    while pending:
        progressed = False
        still = []
        for path in pending:
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                count += 1
                progressed = True
            except OSError:
                still.append(path)  # probably an unmet dep; retry next pass
        pending = still
        if not progressed:
            break  # remaining ones are genuinely unloadable; CT2 will say so if it cares

    _loaded = True
    loaded_count = count
    log.debug("preloaded %d/%d nvidia libs", count, len(libs))
    return count
