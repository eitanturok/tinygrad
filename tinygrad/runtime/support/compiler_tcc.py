import ctypes, os, pathlib, platform, threading
from tinygrad.device import Compiler, CompileError
from tinygrad.helpers import cpu_objdump, cache_dir, OSX
from tinygrad.runtime.autogen import libtcc, libtcc_commit
from tinygrad.runtime.support.c import DLL

class TCCCompiler(Compiler):
  def __init__(self, arch:list[str]):
    super().__init__(f"compile_tcc_obj_{'_'.join(arch)}")
    if libtcc.dll.nm not in DLL._loaded_:  # fail here if libtcc is missing, so the renderer is not picked
      # we need a libtcc that emits ELF for this cpu, a normal build on mac makes Mach-O
      ext, arch = 'dylib' if OSX else 'so', {'aarch64': 'arm64'}.get(m:=platform.machine().lower(), m).upper()
      build = (f"./configure && make tccdefs_.h && "
               f"cc -shared -fPIC -O2 -DONE_SOURCE=1 -DTCC_LIBTCC1='\"\"' -I. libtcc.c -o libtcc.{ext} -DTCC_TARGET_{arch}")
      clone = f"git clone https://github.com/TinyCC/tinycc && cd tinycc && git checkout {libtcc_commit}"
      raise RuntimeError(f"could not load libtcc ({libtcc.dll.emsg}), build it with:\n  {clone} && {build}\n"
                         "and set LIBTCC_PATH to the libtcc it makes")
  def compile(self, src:str) -> bytes:
    errs = []
    @libtcc.TCCErrorFunc
    def on_error(_, msg): errs.append(ctypes.string_at(msg).decode())
    # libtcc can only write an object to a path. tcc deletes and recreates it, so we read it back by path. one file per process and thread
    path = pathlib.Path(cache_dir, "tcc", f"{os.getpid()}-{threading.get_ident()}.o")
    path.parent.mkdir(parents=True, exist_ok=True)
    s = libtcc.tcc_new()
    try:
      libtcc.tcc_set_error_func(s, None, on_error)
      libtcc.tcc_set_output_type(s, libtcc.TCC_OUTPUT_OBJ)
      if libtcc.tcc_compile_string(s, src.encode()) < 0 or libtcc.tcc_output_file(s, str(path).encode()) < 0: raise CompileError("\n".join(errs))
      return path.read_bytes()
    finally:
      libtcc.tcc_delete(s)
      path.unlink(missing_ok=True)
  def disassemble(self, lib:bytes): cpu_objdump(lib)
