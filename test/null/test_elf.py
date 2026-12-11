import unittest, subprocess, platform, struct, ctypes
from tinygrad.runtime.support.compiler_cpu import ClangCompiler
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.runtime.support.c import DLL

class TestElfLoader(unittest.TestCase):
  def test_load_clang_jit_strtab(self):
    src = '''
      int something; // will be a load from a relocation (needed for .rela.text to exist)
      int test(int x) {
        return something + x;
      }
    '''
    args = ('-x', 'c', '-c', '-target', f'{platform.machine()}-none-unknown-elf', '-march=native', '-fPIC', '-O2', '-ffreestanding', '-nostdlib')
    obj = subprocess.check_output(('clang',) + args + ('-', '-o', '-'), input=src.encode('utf-8'))
    _, sections, _ = elf_loader(obj)
    section_names = [sh.name for sh in sections]
    assert '.text' in section_names and '.rela.text' in section_names, str(section_names)
  def test_clang_jit_compiler_external_raise(self):
    src = '''
      int evil_external_function(int);
      int test(int x) {
        return evil_external_function(x+2)*2;
      }
    '''
    with self.assertRaisesRegex(RuntimeError, 'evil_external_function'):
      elf_loader(ClangCompiler([{'AMD64':'x86_64', 'aarch64':'arm64'}.get(m:=platform.machine(), m), "native"]).compile(src))
  def test_link(self):
    src = '''
      float powf(float, float); // from libm
      float test(float x, float y) { return powf(x, y); }
    '''
    args = ('-x', 'c', '-c', '-target', f'{platform.machine()}-none-unknown-elf', '-march=native', '-fPIC', '-O2', '-ffreestanding', '-nostdlib')
    obj = subprocess.check_output(('clang',) + args + ('-', '-o', '-'), input=src.encode())
    with self.assertRaisesRegex(RuntimeError, 'powf'): elf_loader(obj)
    elf_loader(obj, link_libs=[DLL('m', 'm')])
  def test_reloc_symbol_uses_symtab_strtab(self):
    # hand-built ELF64 where .strtab (symbol names) and .shstrtab (section names) are different sections, as in tcc objects
    strtab, shstrtab = b'\0sqrtf\0', b'\0.text\0.rela.text\0.symtab\0.strtab\0.shstrtab\0'
    text = b'\0' * 8
    symtab = struct.pack('<IBBHQQ', 0, 0, 0, 0, 0, 0) + struct.pack('<IBBHQQ', 1, 0x10, 0, 0, 0, 0) # null sym, undefined global "sqrtf"
    rela = struct.pack('<QQq', 0, (1 << 32) | 1, 0) # r_offset=0, r_sym=1, r_type=1, addend=0
    bodies = [b'', text, rela, symtab, strtab, shstrtab]
    # (sh_name, sh_type, sh_link, sh_info, sh_entsize) for: null, .text, .rela.text, .symtab, .strtab, .shstrtab
    metas = [(0, 0, 0, 0, 0), (1, 1, 0, 0, 0), (7, 4, 3, 1, 24), (18, 2, 4, 1, 24), (26, 3, 0, 0, 0), (34, 3, 0, 0, 0)]
    off, shdrs = 64, b''
    for (name, typ, link, info, entsize), body in zip(metas, bodies):
      shdrs += struct.pack('<IIQQQQIIQQ', name, typ, 0, 0, off, len(body), link, info, 1, entsize)
      off += len(body)
    ehdr = b'\x7fELF' + bytes([2, 1, 1]) + b'\0' * 9 + struct.pack('<HHIQQQIHHHHHH', 1, 62, 1, 0, 0, off, 0, 64, 0, 0, 64, len(bodies), 5)
    obj = ehdr + b''.join(bodies) + shdrs
    with self.assertRaisesRegex(RuntimeError, 'sqrtf'): elf_loader(obj)
    libm = DLL('m', 'm')
    _, _, relocs = elf_loader(obj, link_libs=[libm])
    assert relocs[0][1] == ctypes.cast(libm.sqrtf, ctypes.c_void_p).value

if __name__ == '__main__':
  unittest.main()
