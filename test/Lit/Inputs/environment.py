"""environment.py CUDA_CACHE_PATH CUDA_CACHE_MAXSIZE MDIR_COMPILE_CACHE_MAX_MB
TMPDIR: the values that lit was given, empty for none, against what this
test received (test/Lit/environment.test)."""
import os
import sys
import tempfile

cache, maxsize, bound, base = sys.argv[1:5]
assert os.environ.get("CUDA_CACHE_PATH", "") == cache, (os.environ.get("CUDA_CACHE_PATH"), cache)
print("the cache of the driver is that of the suite")
assert os.environ.get("CUDA_CACHE_MAXSIZE", "") == maxsize, (os.environ.get("CUDA_CACHE_MAXSIZE"), maxsize)
print("the bound of the driver's cache is that of the suite")
assert os.environ.get("MDIR_COMPILE_CACHE_MAX_MB", "") == bound, (
    os.environ.get("MDIR_COMPILE_CACHE_MAX_MB"), bound)
print("the bound of the compile cache is that of the suite")
here = os.path.realpath(tempfile.gettempdir())
assert not base or here.startswith(os.path.realpath(base) + os.sep), (here, base)
print("temporary files are under the directory of the suite")
