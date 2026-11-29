"""compile_threads.py WORKERS GIVEN: the MDIR_COMPILE_THREADS this test
received, against the cores it may run on, which are the suite's
(test/Lit/compile-threads-gpu.test)."""
import os
import sys

workers, given = int(sys.argv[1]), sys.argv[2] == "1"
threads = int(os.environ["MDIR_COMPILE_THREADS"])
cores = len(os.sched_getaffinity(0))
if not given:
    assert threads == max(1, cores // workers), (threads, cores, workers)
    assert threads * workers <= max(cores, workers), (threads, cores, workers)
print("the tests together take at most the cores of the suite")
