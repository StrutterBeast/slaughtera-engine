"""Code generators: ROSe V program -> vendor source."""
import struct

C_OPS = {"add": "+", "sub": "-", "mul": "*", "div": "/", "lt": "<", "gt": ">"}


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def opencl_c(p):
    """Used by the AMD and Intel drivers."""
    args = ["__global const float *src", "__global float *dst"]
    args += [f"float a{i}" for i in range(len(p["params"]))]
    out = ["#pragma OPENCL FP_CONTRACT OFF",
           f"__kernel void {p['name']}({', '.join(args)}) {{",
           f"  size_t base = get_global_id(0) * {p['stride']};"]
    for op, *a in p["code"]:
        if op == "store":
            out.append(f"  dst[base + {a[0]}] = r{a[1]};")
            continue
        d, *x = a
        kind = "int" if p["types"][d] == "b" else "float"
        if op == "param":    rhs = f"a{x[0]}"
        elif op == "const":  rhs = f"as_float(0x{_bits(x[0]):08x}u)"
        elif op == "load":   rhs = f"src[base + {x[0]}]"
        elif op == "neg":    rhs = f"-r{x[0]}"
        elif op == "select": rhs = f"r{x[0]} ? r{x[1]} : r{x[2]}"
        else:                rhs = f"r{x[0]} {C_OPS[op]} r{x[1]}"
        out.append(f"  {kind} r{d} = {rhs};")
    return "\n".join(out + ["}"]) + "\n"


def ptx(p):
    """NVIDIA PTX. The .rn suffixes also stop ptxas fusing mul+add."""
    n = max(len(p["types"]), 1)
    params = [".param .u64 src", ".param .u64 dst"]
    params += [f".param .f32 a{i}" for i in range(len(p["params"]))] + [".param .u32 count"]
    out = [".version 7.0", ".target sm_50", ".address_size 64",
           f".visible .entry {p['name']}({', '.join(params)})", "{",
           f"  .reg .f32 %f<{n}>;",
           f"  .reg .pred %p<{n}>;", "  .reg .pred %done;",
           "  .reg .u32 %r<4>;", "  .reg .u64 %rd<4>;",
           "  mov.u32 %r0, %ctaid.x;", "  mov.u32 %r1, %ntid.x;", "  mov.u32 %r2, %tid.x;",
           "  mad.lo.u32 %r3, %r0, %r1, %r2;",
           "  ld.param.u32 %r0, [count];", "  setp.ge.u32 %done, %r3, %r0;", "  @%done ret;",
           f"  mul.wide.u32 %rd0, %r3, {p['stride'] * 4};"]
    for reg, name in ((1, "src"), (2, "dst")):
        out += [f"  ld.param.u64 %rd{reg}, [{name}];",
                f"  cvta.to.global.u64 %rd{reg}, %rd{reg};",
                f"  add.u64 %rd{reg}, %rd{reg}, %rd0;"]
    mnemonic = {"add": "add.rn", "sub": "sub.rn", "mul": "mul.rn", "div": "div.rn"}
    for op, *a in p["code"]:
        if op == "store":
            out.append(f"  st.global.f32 [%rd2+{a[0] * 4}], %f{a[1]};")
            continue
        d, *x = a
        if op == "param":      line = f"ld.param.f32 %f{d}, [a{x[0]}]"
        elif op == "const":    line = f"mov.f32 %f{d}, 0f{_bits(x[0]):08X}"
        elif op == "load":     line = f"ld.global.f32 %f{d}, [%rd1+{x[0] * 4}]"
        elif op == "neg":      line = f"neg.f32 %f{d}, %f{x[0]}"
        elif op in ("lt", "gt"): line = f"setp.{op}.f32 %p{d}, %f{x[0]}, %f{x[1]}"
        elif op == "select":   line = f"selp.f32 %f{d}, %f{x[1]}, %f{x[2]}, %p{x[0]}"
        else:                  line = f"{mnemonic[op]}.f32 %f{d}, %f{x[0]}, %f{x[1]}"
        out.append(f"  {line};")
    return "\n".join(out + ["  ret;", "}"]) + "\n"


def c99(p):
    """Multithreaded host CPU code."""
    out = ["#include <math.h>", "#include <stdint.h>", "#include <string.h>",
           "static inline float f32(uint32_t u){float f; memcpy(&f,&u,4); return f;}",
           "void kernel(const float *restrict src, float *restrict dst, long count, const float *a) {",
           "  #pragma omp parallel for if(count > 4096)",
           "  for (long i = 0; i < count; i++) {",
           f"    long base = i * {p['stride']};"]
    for op, *a in p["code"]:
        if op == "store":
            out.append(f"    dst[base + {a[0]}] = r{a[1]};")
            continue
        d, *x = a
        kind = "int" if p["types"][d] == "b" else "float"
        if op == "param":    rhs = f"a[{x[0]}]"
        elif op == "const":  rhs = f"f32(0x{_bits(x[0]):08x}u)"
        elif op == "load":   rhs = f"src[base + {x[0]}]"
        elif op == "neg":    rhs = f"-r{x[0]}"
        elif op == "select": rhs = f"r{x[0]} ? r{x[1]} : r{x[2]}"
        else:                rhs = f"r{x[0]} {C_OPS[op]} r{x[1]}"
        out.append(f"    {kind} r{d} = {rhs};")
    return "\n".join(out + ["  }", "}"]) + "\n"
