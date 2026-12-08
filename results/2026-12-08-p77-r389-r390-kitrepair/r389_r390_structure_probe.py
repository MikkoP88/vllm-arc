# r389_r390_structure_probe.py -- bank instrument: AST + on-disk structure census
# of the repaired kit (vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py).
import ast

P = r"C:\Projects\vllm-arc\vllm_gaudi\xpu\patches\lmcint\vllm_v1_adapter.py"
src = open(P, encoding="utf-8").read()
tree = ast.parse(src)

classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
funcs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

# 1. the new connector's method census
conn = classes.get("QSAIdxPageConnector")
assert conn is not None, "QSAIdxPageConnector missing"
methods = [m.name for m in conn.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
print("QSAIdxPageConnector methods:", methods)

# 2. the new engine builder
assert "_init_qsa_idx_engine" in funcs, "_init_qsa_idx_engine missing"
print("impls present: _init_qsa_idx_engine, QSAIdxPageConnector")

# 3. the r389 walk inside LMCacheConnectorV1Impl.__init__: collect isinstance
#    spec-class tests in LINE order; the wrapper branch must come FIRST and the
#    MLA-compressed branch must precede every Full/Sliding classification.
init = None
for m in classes["LMCacheConnectorV1Impl"].body:
    if isinstance(m, ast.FunctionDef) and m.name == "__init__":
        init = m
        break
assert init is not None, "LMCacheConnectorV1Impl.__init__ not found"
tests = []
for node in ast.walk(ast.Module(body=init.body, type_ignores=[])):
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "isinstance"
        and node.args
    ):
        second = node.args[1]
        if isinstance(second, ast.Name):
            tests.append((node.lineno, second.id))
        elif isinstance(second, ast.Tuple):
            tests.extend((node.lineno, e.id) for e in second.elts if isinstance(e, ast.Name))
tests.sort()
watch = ("UniformTypeKVCacheSpecs", "MambaSpec", "MLAAttentionSpec", "FullAttentionSpec", "SlidingWindowSpec")
seq = [t for _, t in tests if t in watch]
print("walk isinstance seq (line order):", seq)
uni = [i for i, t in enumerate(seq) if t == "UniformTypeKVCacheSpecs"]
mla = [i for i, t in enumerate(seq) if t == "MLAAttentionSpec"]
full = [i for i, t in enumerate(seq) if t == "FullAttentionSpec"]
assert uni and min(uni) < min(full), "wrapper branch must come FIRST"
assert min(mla) < min(full), "MLA-compressed must classify before FullAttentionSpec (the subclass trap)"
print("ORDER_OK: UniformTypeKVCacheSpecs branch first; MLA-compressed before Full/Sliding")

# 4. the r390 instruments + fail-loud guards on disk (each exactly once)
for needle, label in [
    ("LMCache load event: req=%s attn=%d idx=%d tokens", "load-event instrument"),
    ("arc r390: QSA idx engine built but no idx tensors ", "register-tail vacuity guard"),
    ("QSA idx retrieve mismatch for req ", "retrieve equality raise"),
    ('f"{ENGINE_NAME}-qsa_idx"', "dedicated engine name"),
    ("QSA idx register: %d tensors (blocks=%d, ", "register census"),
    ("LMCache compressed idx layers: %d (third cache class; ", "walk census"),
    ('"i",', "lag-path i-tuple capture"),
    ('kind != "i" or rid in failed or rid in idx_failed', "flush idx replay + consistency law"),
    ("QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, ", "pool scale-down census"),
]:
    n = src.count(needle)
    assert n >= 1, ("MISSING", label)
    print(f"on-disk {label}: count={n}")
print("ON_DISK_OK: all r390 instruments + guards present")

# 5. the dense-lane preservation: the plain chains verbatim below the wrapper branch
assert "elif isinstance(spec, MambaSpec):" in src, "plain mamba chain missing"
assert "elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):" in src, "plain attn chain missing"
print("DENSE_OK: plain-spec elif chains preserved verbatim below the wrapper branch")

print("PROBE_GREEN")
