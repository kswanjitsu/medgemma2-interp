"""A small calculator for model written Python. It walks the syntax tree and allows arithmetic only.

Model output is never passed to exec or eval. No imports, attributes, files, loops or function definitions.
"""
import ast
import math
import operator as op

BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.FloorDiv: op.floordiv, ast.Mod: op.mod}
CMP = {ast.Lt: op.lt, ast.LtE: op.le, ast.Gt: op.gt, ast.GtE: op.ge, ast.Eq: op.eq, ast.NotEq: op.ne,
       ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
FUNCS = {
    "min": min, "max": max, "abs": abs, "round": round, "int": int, "float": float, "sum": lambda *a: sum(a),
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "ln": math.log, "log10": math.log10, "pow": None,
}


class CalcError(Exception):
    pass


def _pow(a, b):
    return math.pow(a, b)  # floats only, so huge powers overflow instead of hanging


def _num(x):
    if isinstance(x, (bool, int, float)):
        if isinstance(x, int) and abs(x) > 10**18:
            raise CalcError("number too large")
        return x
    raise CalcError("numbers only")


def run(code):
    """Run the code and return the value of `answer`."""
    if len(code) > 20000:
        raise CalcError("too long")
    env = {"pi": math.pi, "e": math.e}

    def ev(n):
        if isinstance(n, ast.Constant):
            return n.value if n.value is None or isinstance(n.value, str) else _num(n.value)
        if isinstance(n, (ast.List, ast.Tuple)):  # for tests such as: "cough" in ["cough", "fever"]
            return [ev(x) for x in n.elts]
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise CalcError(f"unknown name {n.id}")
            return env[n.id]
        if isinstance(n, ast.BinOp):
            a, b = _num(ev(n.left)), _num(ev(n.right))
            if isinstance(n.op, ast.Pow):
                return _pow(a, b)
            if type(n.op) in BIN:
                return _num(BIN[type(n.op)](a, b))
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            if isinstance(n.op, ast.Not):
                return not v
            if isinstance(n.op, ast.USub):
                return -_num(v)
            if isinstance(n.op, ast.UAdd):
                return _num(v)
        if isinstance(n, ast.BoolOp):
            vals = (ev(v) for v in n.values)
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for o, r in zip(n.ops, n.comparators):
                right = ev(r)
                if type(o) not in CMP:
                    raise CalcError("comparison not allowed")
                if not CMP[type(o)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n, ast.Call) and not n.keywords:
            f = n.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "math":
                name = f.attr
            elif isinstance(f, ast.Name):
                name = f.id
            else:
                raise CalcError("call not allowed")
            if name not in FUNCS:
                raise CalcError(f"function {name} not allowed")
            args = [_num(ev(a)) for a in n.args]
            return _pow(*args) if name == "pow" else _num(FUNCS[name](*args))
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "math" and n.attr in ("pi", "e"):
            return getattr(math, n.attr)
        raise CalcError(f"{type(n).__name__} not allowed")

    def block(body):
        for s in body:
            if isinstance(s, ast.Assign) and all(isinstance(t, ast.Name) for t in s.targets):
                v = ev(s.value)
                for t in s.targets:
                    env[t.id] = v
            elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                env[s.target.id] = ev(ast.BinOp(ast.Name(s.target.id), s.op, s.value))
            elif isinstance(s, ast.If):
                block(s.body if ev(s.test) else s.orelse)
            elif isinstance(s, ast.Pass) or (isinstance(s, ast.Import) and all(a.name == "math" and not a.asname for a in s.names)):
                continue  # "import math" is a no-op: math functions are built in above
            elif isinstance(s, ast.Expr) and (
                isinstance(s.value, ast.Constant)
                or (isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name) and s.value.func.id == "print")
            ):
                continue  # comments as strings, and print(answer), are skipped without being run
            else:
                raise CalcError(f"{type(s).__name__} not allowed")

    try:
        block(ast.parse(code).body)
        return float(_num(env["answer"]))
    except CalcError:
        raise
    except Exception as err:  # syntax errors, divide by zero, overflow, missing answer
        raise CalcError(f"{type(err).__name__}: {err}") from err
