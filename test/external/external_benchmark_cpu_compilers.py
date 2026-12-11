# the real compile time of each CPU backend with the disk cache off: only the time inside Compiler.compile_cached, in ms per kernel
# no scheduling, loading or running. every measurement is a fresh process, with the default worker pool setting (PARALLEL)
# the pool lowers and compiles in spawned workers, so the timer is installed in every process by a sitecustomize.py on PYTHONPATH:
# each compile_cached call appends its ms to the file in $COMPILE_TIMES, the parent sums it. calls timed must equal kernels expected
# LIBTCC_PATH=/path/to/libtcc.dylib python test/external/external_benchmark_cpu_compilers.py       (K=3 rounds by default)
import os, statistics, subprocess, sys, tempfile
N, K = 32, int(os.getenv("K", 3))
BACKENDS = ("CLANG", "LLVM", "TCC")
KERNELS = {"tiny unbatched": 2*N, "tiny batched": 2*N, "elementwise 1M": 1, "reduce 1M": 2, "matmul 512": 1}  # expected kernels compiled
SITECUSTOMIZE = """
import importlib.abc, importlib.util, os, sys, time
class Hook(importlib.abc.MetaPathFinder):  # wrap Compiler.compile_cached right after tinygrad.device is executed
  def find_spec(self, name, path, target=None):
    if name != "tinygrad.device": return None
    sys.meta_path.remove(self)
    spec = importlib.util.find_spec(name)
    exec_module = spec.loader.exec_module
    def patched(module):
      exec_module(module)
      orig = module.Compiler.compile_cached
      def timed(self, src):
        st = time.perf_counter()
        try: return orig(self, src)
        finally:
          with open(os.environ["COMPILE_TIMES"], "a") as f: f.write(f"{(time.perf_counter() - st) * 1000}\\n")
      module.Compiler.compile_cached = timed
    spec.loader.exec_module = patched
    return spec
sys.meta_path.insert(0, Hook())
"""

if __name__ == "__main__":
  if len(sys.argv) > 1:  # one measurement of one workload
    from tinygrad import Tensor
    a, b = Tensor.rand(1_000_000).realize(), Tensor.rand(512, 512).realize()  # setup
    # a new shape is a new program, and each tiny realize is 2 kernels (elementwise + reduce). batched: all programs in one realize
    work = {"tiny unbatched": lambda: [(Tensor.ones(100+i)*2+1).sum().realize() for i in range(N)],
            "tiny batched": lambda: Tensor.realize(*[(Tensor.ones(300+i)*2+1).sum() for i in range(N)]),
            "elementwise 1M": lambda: (a*2+1).realize(), "reduce 1M": lambda: a.sum().realize(), "matmul 512": lambda: (b@b).realize()}[sys.argv[1]]
    open(os.environ["COMPILE_TIMES"], "w").close()  # forget the setup
    work()
  else:
    tmp = tempfile.mkdtemp()
    with open(f"{tmp}/sitecustomize.py", "w") as f: f.write(SITECUSTOMIZE)
    def measure(backend, workload):  # ms per kernel
      env = {**os.environ, "DEV": f"CPU:{backend}", "CACHELEVEL": "0", "COMPILE_TIMES": f"{tmp}/times", "PYTHONPATH": os.pathsep.join(
        [tmp] + os.environ.get("PYTHONPATH", "").split(os.pathsep))}
      subprocess.check_call([sys.executable, __file__, workload], env=env)
      times = [float(l) for l in open(f"{tmp}/times").read().split()]
      assert len(times) == KERNELS[workload], f"{backend} {workload}: {len(times)} timed calls, {KERNELS[workload]} kernels expected"
      return sum(times) / len(times)
    res = {}
    for _ in range(K):  # interleaved rounds
      for w in KERNELS:
        for backend in BACKENDS: res.setdefault((w, backend), []).append(measure(backend, w))
    print(f"\ncompile time per kernel, cache off, default worker pool: mean ± std over {K} fresh processes")
    print(f"{'workload':16s} {'kernels':>7s} {'backend':>8s} {'compile (ms)':>18s} {'speedup vs clang':>17s}")
    for w in KERNELS:
      clang = statistics.mean(res[(w, "CLANG")])
      for backend in BACKENDS:
        mean, std = statistics.mean(res[(w, backend)]), statistics.stdev(res[(w, backend)]) if K > 1 else 0.0
        print(f"{w:16s} {KERNELS[w]:7d} {backend:>8s} {mean:9.3f} ± {std:6.3f} {clang/mean:16.1f}x")
      print()
