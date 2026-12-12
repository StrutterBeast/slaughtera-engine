"""Compile a restricted Python function into ROSe V intermediate code.

Model: one invocation per element. `src[k]` reads field k of this element,
`dst[k] = v` writes it. All values are float32. No loops or branches;
use `a if cond else b`, which lowers to a select.
"""
import ast
import inspect
import textwrap

BINOPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
COMPARES = {ast.Lt: "lt", ast.Gt: "gt"}


class CompileError(Exception):
    pass


class _Lowering:
    def __init__(self, params, stride):
        self.code, self.types, self.env = [], [], {}
        self.stride = stride
        for i, name in enumerate(params):
            self.env[name] = self.emit("param", "f", i)

    def emit(self, op, kind, *args):
        reg = len(self.types)
        self.types.append(kind)
        self.code.append([op, reg, *args])
        return reg

    def field(self, node):
        k = node.slice
        if not (isinstance(k, ast.Constant) and type(k.value) is int and 0 <= k.value < self.stride):
            raise CompileError(f"line {node.lineno}: field must be a constant in [0, {self.stride})")
        return k.value

    def expr(self, node, want="f"):
        match node:
            case ast.Constant(value=int() | float() as v):
                reg = self.emit("const", "f", float(v))
            case ast.Name(id=name) if name in self.env:
                reg = self.env[name]
            case ast.Subscript(value=ast.Name(id="src")):
                reg = self.emit("load", "f", self.field(node))
            case ast.BinOp(left=a, op=op, right=b) if type(op) in BINOPS:
                reg = self.emit(BINOPS[type(op)], "f", self.expr(a), self.expr(b))
            case ast.UnaryOp(op=ast.USub(), operand=a):
                reg = self.emit("neg", "f", self.expr(a))
            case ast.Compare(left=a, ops=[op], comparators=[b]) if type(op) in COMPARES:
                reg = self.emit(COMPARES[type(op)], "b", self.expr(a), self.expr(b))
            case ast.IfExp(test=c, body=a, orelse=b):
                reg = self.emit("select", "f", self.expr(c, "b"), self.expr(a), self.expr(b))
            case _:
                raise CompileError(f"line {node.lineno}: unsupported: {ast.unparse(node)}")
        if self.types[reg] != want:
            raise CompileError(f"line {node.lineno}: type mismatch in {ast.unparse(node)}")
        return reg

    def statement(self, node):
        match node:
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                kind = "b" if isinstance(value, ast.Compare) else "f"
                self.env[name] = self.expr(value, kind)
            case ast.Assign(targets=[ast.Subscript(value=ast.Name(id="dst")) as t], value=value):
                self.code.append(["store", self.field(t), self.expr(value)])
            case ast.Expr(value=ast.Constant(value=str())):
                pass  # docstring
            case _:
                raise CompileError(f"line {node.lineno}: unsupported statement")


def compile_kernel(fn, stride):
    """fn(src, dst, *float_params) -> program dict."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    names = [a.arg for a in tree.args.args]
    if names[:2] != ["src", "dst"]:
        raise CompileError("kernel signature must start with (src, dst)")
    low = _Lowering(names[2:], stride)
    for node in tree.body:
        low.statement(node)
    return {"name": fn.__name__, "stride": stride, "params": names[2:],
            "types": "".join(low.types), "code": low.code}
