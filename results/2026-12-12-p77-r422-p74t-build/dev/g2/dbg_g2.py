import importlib.util, os, sys, io
REPO = r"C:\Projects\vllm-arc"
old = "'ST = pathlib.Path(\"/tmp/p74t_st\")', 1),"
new = "'ST = pathlib.Path(\"/tmp/p74t_stX\")', 1),"
src = io.open(os.path.join(REPO, "tools/ar/r422_make_tool_pair.py"), encoding="utf-8", newline="").read()
print("needle count", src.count(old))
mut = os.path.join(REPO, "tools", "ar", ".dbg_g2_mut.py")
io.open(mut, "w", encoding="utf-8", newline="\n").write(src.replace(old, new, 1))
spec = importlib.util.spec_from_file_location("r422_make_tool_pair_mut", mut)
M = importlib.util.module_from_spec(spec); sys.modules[spec.name] = M; spec.loader.exec_module(M)
start = "def _list_block" + "(text, head):"
self_end = "\n" + "# ---------------- the r422 gates + main (authored)"
blob_end = "\n" + "def main():"
region, _, _ = M.slice_once(M.rd(os.path.abspath(mut)), start, self_end, False, "x")
want, _, _ = M.slice_once(M.blob_text(M.R422_SHA, M.R419_GEN_REL), start, blob_end, False, "y")
print("region len", len(region), "blob len", len(want), "stX in blob-region:", "p74t_stX" in want, "stX in self:", "p74t_stX" in region)
for o, n, c in M.MACHINERY_RENAMES:
    want = M.replace_all(want, o, n, c, "r")
print("after renames: want len", len(want), "stX in want:", "p74t_stX" in want, "equal:", want == region)
try:
    M.machinery_gate(); print("GATE PASSED")
except SystemExit as e:
    print("REFUSED", str(e)[:200])
os.remove(mut)
