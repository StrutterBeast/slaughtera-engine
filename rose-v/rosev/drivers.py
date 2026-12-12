"""Device drivers. Each offers: load, alloc, write, read, launch, close."""
import ctypes as C
import ctypes.util
import sys

import numpy as np

from .emit import c99, opencl_c, ptx
from .native import build


class CpuDriver:
    """Reference implementation: defines what every other driver must compute."""
    name = "cpu"

    def load(self, program):
        return program

    def alloc(self, nbytes):
        return np.zeros(nbytes // 4, np.float32)

    def write(self, buf, data):
        buf[:] = data.ravel()

    def read(self, buf, out):
        out.ravel()[:] = buf

    def launch(self, p, src, dst, params, count):
        s, d = src.reshape(count, p["stride"]), dst.reshape(count, p["stride"])
        f = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
             "neg": np.negative, "lt": np.less, "gt": np.greater, "select": np.where}
        r = {}
        with np.errstate(all="ignore"):
            for op, *a in p["code"]:
                if op == "store":
                    d[:, a[0]] = r[a[1]]
                    continue
                reg, *x = a
                if op == "param":   r[reg] = np.float32(params[x[0]])
                elif op == "const": r[reg] = np.float32(x[0])
                elif op == "load":  r[reg] = s[:, x[0]].copy()
                else:               r[reg] = f[op](*(r[i] for i in x))

    def close(self):
        pass


class NativeCpuDriver(CpuDriver):
    """Compiles kernels to machine code; multithreaded when OpenMP is available."""
    name = "native"

    def __init__(self):
        build("int rosev_probe(void) { return 0; }")

    def load(self, program):
        lib = build(c99(program))
        lib.kernel.argtypes = [C.c_void_p, C.c_void_p, C.c_long, C.c_void_p]
        lib.kernel.restype = None
        return lib.kernel

    def launch(self, kernel, src, dst, params, count):
        values = (C.c_float * len(params))(*params)
        kernel(src.ctypes.data, dst.ctypes.data, count, values)


class NvidiaDriver:
    """PTX through the CUDA driver library (libcuda), no CUDA toolkit needed."""
    name = "nvidia"
    GROUP = 64

    def __init__(self):
        self.lib = C.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        dev, self.ctx, self.buffers, self.modules = C.c_int(), C.c_void_p(), [], []
        self._call("cuInit", 0)
        self._call("cuDeviceGet", C.byref(dev), 0)
        self._call("cuCtxCreate_v2", C.byref(self.ctx), 0, dev)

    def _call(self, fn, *args):
        code = getattr(self.lib, fn)(*args)
        if code:
            raise RuntimeError(f"{fn} failed with CUDA error {code}")

    def load(self, program):
        module, func = C.c_void_p(), C.c_void_p()
        self._call("cuModuleLoadData", C.byref(module), ptx(program).encode())
        self.modules.append(module)
        self._call("cuModuleGetFunction", C.byref(func), module, program["name"].encode())
        return func

    def alloc(self, nbytes):
        buf = C.c_uint64()
        self._call("cuMemAlloc_v2", C.byref(buf), C.c_size_t(nbytes))
        self.buffers.append(buf)
        return buf

    def write(self, buf, data):
        self._call("cuMemcpyHtoD_v2", buf, C.c_void_p(data.ctypes.data), C.c_size_t(data.nbytes))

    def read(self, buf, out):
        self._call("cuMemcpyDtoH_v2", C.c_void_p(out.ctypes.data), buf, C.c_size_t(out.nbytes))

    def launch(self, func, src, dst, params, count):
        values = [src, dst, *map(C.c_float, params), C.c_uint32(count)]
        argv = (C.c_void_p * len(values))(*(C.addressof(v) for v in values))
        groups = (count + self.GROUP - 1) // self.GROUP
        self._call("cuLaunchKernel", func, groups, 1, 1, self.GROUP, 1, 1, 0, None, argv, None)
        self._call("cuCtxSynchronize")

    def close(self):
        for buf in self.buffers:
            self.lib.cuMemFree_v2(buf)
        for module in self.modules:
            self.lib.cuModuleUnload(module)
        self.lib.cuCtxDestroy_v2(self.ctx)


class _OpenCLDriver:
    VENDOR = None  # PCI vendor id; None accepts any device
    TYPES = 0xFFFFFFFF  # CL_DEVICE_TYPE mask

    def __init__(self):
        path = ctypes.util.find_library("OpenCL") or "libOpenCL.so.1"
        self.cl = cl = C.CDLL(path)
        P, U, Z, I = C.c_void_p, C.c_uint32, C.c_size_t, C.c_int32
        err = C.POINTER(I)
        for fn, res, args in (
            ("clCreateContext", P, [P, U, P, P, P, err]),
            ("clCreateCommandQueue", P, [P, P, C.c_uint64, err]),
            ("clCreateProgramWithSource", P, [P, U, P, P, err]),
            ("clBuildProgram", I, [P, U, P, C.c_char_p, P, P]),
            ("clGetProgramBuildInfo", I, [P, P, U, Z, P, P]),
            ("clCreateKernel", P, [P, C.c_char_p, err]),
            ("clCreateBuffer", P, [P, C.c_uint64, Z, P, err]),
            ("clSetKernelArg", I, [P, U, Z, P]),
            ("clEnqueueWriteBuffer", I, [P, P, U, Z, Z, P, U, P, P]),
            ("clEnqueueReadBuffer", I, [P, P, U, Z, Z, P, U, P, P]),
            ("clEnqueueNDRangeKernel", I, [P, P, U, P, P, P, U, P, P]),
            ("clFinish", I, [P]), ("clReleaseMemObject", I, [P]), ("clReleaseKernel", I, [P]),
            ("clReleaseProgram", I, [P]), ("clReleaseCommandQueue", I, [P]),
            ("clReleaseContext", I, [P])):
            f = getattr(cl, fn)
            f.restype, f.argtypes = res, args
        self.device = self._find_device()
        self.owned = []
        devs = (P * 1)(self.device)
        self.ctx = self._make("clCreateContext", None, 1, devs, None, None)
        self.queue = self._make("clCreateCommandQueue", self.ctx, self.device, 0)

    def _check(self, code, what):
        if code:
            raise RuntimeError(f"{what} failed with OpenCL error {code}")

    def _make(self, fn, *args):
        code = C.c_int32()
        handle = getattr(self.cl, fn)(*args, C.byref(code))
        self._check(code.value, fn)
        return handle

    def _find_device(self):
        n = C.c_uint32()
        self._check(self.cl.clGetPlatformIDs(0, None, C.byref(n)), "clGetPlatformIDs")
        platforms = (C.c_void_p * n.value)()
        self.cl.clGetPlatformIDs(n, platforms, None)
        kinds = C.c_uint64(self.TYPES)
        for platform in platforms:
            m = C.c_uint32()
            if self.cl.clGetDeviceIDs(C.c_void_p(platform), kinds, 0, None, C.byref(m)):
                continue
            devices = (C.c_void_p * m.value)()
            self.cl.clGetDeviceIDs(C.c_void_p(platform), kinds, m, devices, None)
            for device in devices:
                vendor = C.c_uint32()
                self.cl.clGetDeviceInfo(C.c_void_p(device), 0x1001, C.c_size_t(4), C.byref(vendor), None)
                if self.VENDOR in (None, vendor.value):
                    return device
        raise RuntimeError(f"no OpenCL device for the {self.name} driver")

    def load(self, program):
        text = C.c_char_p(opencl_c(program).encode())
        prog = self._make("clCreateProgramWithSource", self.ctx, 1, C.byref(text), None)
        devs = (C.c_void_p * 1)(self.device)
        if self.cl.clBuildProgram(prog, 1, devs, b"", None, None):
            log = C.create_string_buffer(16384)
            self.cl.clGetProgramBuildInfo(prog, self.device, 0x1183, len(log), log, None)
            raise RuntimeError(log.value.decode(errors="replace"))
        kernel = self._make("clCreateKernel", prog, program["name"].encode())
        self.owned += [("clReleaseKernel", kernel), ("clReleaseProgram", prog)]
        return kernel

    def alloc(self, nbytes):
        buf = self._make("clCreateBuffer", self.ctx, 1, nbytes, None)
        self.owned.append(("clReleaseMemObject", buf))
        return buf

    def write(self, buf, data):
        self._check(self.cl.clEnqueueWriteBuffer(
            self.queue, buf, 1, 0, data.nbytes, data.ctypes.data, 0, None, None), "write")

    def read(self, buf, out):
        self._check(self.cl.clEnqueueReadBuffer(
            self.queue, buf, 1, 0, out.nbytes, out.ctypes.data, 0, None, None), "read")

    def launch(self, kernel, src, dst, params, count):
        values = [C.c_void_p(src), C.c_void_p(dst), *map(C.c_float, params)]
        for i, v in enumerate(values):
            self._check(self.cl.clSetKernelArg(kernel, i, C.sizeof(v), C.byref(v)), "set arg")
        size = C.c_size_t(count)
        self._check(self.cl.clEnqueueNDRangeKernel(
            self.queue, kernel, 1, None, C.byref(size), None, 0, None, None), "launch")
        self._check(self.cl.clFinish(self.queue), "finish")

    def close(self):
        for release, handle in self.owned:
            getattr(self.cl, release)(handle)
        self.cl.clReleaseCommandQueue(self.queue)
        self.cl.clReleaseContext(self.ctx)


class AmdDriver(_OpenCLDriver):
    name, VENDOR = "amd", 0x1002
    TYPES = 4  # GPU only


class IntelDriver(_OpenCLDriver):
    name, VENDOR = "intel", 0x8086
    TYPES = 4  # GPU only, not the Intel CPU runtime


class AnyOpenCLDriver(_OpenCLDriver):
    name = "opencl"


DRIVERS = {d.name: d for d in (NvidiaDriver, AmdDriver, IntelDriver, AnyOpenCLDriver,
                            NativeCpuDriver, CpuDriver)}
