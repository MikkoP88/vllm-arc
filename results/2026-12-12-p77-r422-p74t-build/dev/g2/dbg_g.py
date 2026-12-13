import importlib.util, os, sys, time
REPO = r"C:\Projects\vllm-arc"
sys.argv = ["x"]
spec = importlib.util.spec_from_file_location("st", os.path.join(REPO, "tools", "ar", "r422_gate_selftest.py"))
S = importlib.util.module_from_spec(spec); sys.modules["st"] = S; spec.loader.exec_module(S)
for i in range(2):
    try:
        S._section_g(); print("G OK run", i)
    except SystemExit as e:
        print("G FAIL run", i, str(e)[:160])
print("pyc for mut:", [f for f in os.listdir(os.path.join(REPO, "tools", "ar", "__pycache__")) if "mut" in f] if os.path.isdir(os.path.join(REPO, "tools", "ar", "__pycache__")) else "no __pycache__")
