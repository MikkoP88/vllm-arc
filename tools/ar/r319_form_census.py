#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""r319_form_census.py — the three-pass holding instrument: the pass-3
mechanical form/best-practice census across the 29 fork docs (trailing
whitespace, blank runs, tabs, doubled words, typos, double spaces, dash /
unit / capitalization conventions, bare URLs, "here" link text). Every hit
is classified against the corpus's own dominant convention before any fix.
Re-runnable at any future HEAD (the r319 bank's form_census.txt output);
run from the repo root with PYTHONIOENCODING=utf-8 on Windows.

The 29-doc list mirrors validate_docs.py's effective corpus (18 explicit +
the 11 auto-discovered reports); if the corpus grows, extend the list."""
import re

FORK_DOCS = [
    "README.md",
    "CHANGELOG.md",
    "docs/STATUS-arc.md",
    "docs/PERFORMANCE-arc.md",
    "docs/CONFIGURATION-arc.md",
    "docs/TESTING-arc.md",
    "docs/MIGRATION-arc.md",
    "docs/PATCHES-arc.md",
    "docs/MX-RESEARCH-arc.md",
    "docs/envs.md",
    "docs/release_notes.md",
    "docs/history/STATUS_HISTORY.md",
    "docs/history/PERFORMANCE_HISTORY.md",
    "docs/history/CONFIGURATION_HISTORY.md",
    "docs/history/TESTING_HISTORY.md",
    "docs/history/MIGRATION_HISTORY.md",
    "docs/reports/README.md",
    "docs/reports/qwen3.8-27b-fp8-kv-cache-dtype.md",
    "docs/reports/METHODOLOGY.md",
    "docs/reports/gemma-4-31b-kv-cache-dtype.md",
    "docs/reports/gemma-4-31b-fp8.md",
    "docs/reports/gemma-4-31b-mxfp4.md",
    "docs/reports/gemma-4-31b-mxfp8.md",
    "docs/reports/qwen3.8-27b-fp8-k0.md",
    "docs/reports/qwen3.8-27b-fp8-k3.md",
    "docs/reports/qwen3.8-27b-mxfp4-k0.md",
    "docs/reports/qwen3.8-27b-mxfp4-k3.md",
    "docs/reports/qwen3.8-27b-mxfp8-k0.md",
    "docs/reports/qwen3.8-27b-mxfp8-k3.md",
]

hits = {}


def rec(doc, kind, detail):
    hits.setdefault(kind, []).append((doc, detail))


def count_in(doc, needle):
    with open(doc, encoding="utf-8") as f:
        return f.read().count(needle)


def in_code_or_table(line):
    stripped = line.lstrip()
    return (stripped.startswith("|") or stripped.startswith("    ")
            or stripped.startswith("```"))


for doc in FORK_DOCS:
    with open(doc, encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    for i, ln in enumerate(lines, 1):
        # A. trailing whitespace
        if ln != ln.rstrip():
            rec(doc, "trailing-ws", f"{i}")
        # E/F. doubled words / common typos (word-boundary, case-insensitive)
        low = " " + ln.lower() + " "
        for m in re.finditer(r"\b(\w+) \1\b", low):
            w = m.group(1)
            if w in ("tok", "s", "i", "x", "9", "8", "0", "k", "no", "on"):
                continue  # numerals/labels/tokens; table cells excluded below
            if in_code_or_table(ln):
                continue
            rec(doc, "doubled-word", f"{i}: {ln.strip()[:90]!r}")
            break
        for typo in ("seperate", "occured", "recieve", "informations",
                     "runing ", " wich ", " teh ", "immediatelly",
                     "accomodate"):
            if typo in low:
                rec(doc, "typo", f"{i}: {typo} -> {ln.strip()[:80]!r}")
        # double space mid-sentence (not table/code, not heading underline)
        if (not in_code_or_table(ln) and not ln.startswith("#")
                and re.search(r"\S  +\S", ln)):
            rec(doc, "double-space", f"{i}: {ln.strip()[:90]!r}")
    if text and not text.endswith("\n"):
        rec(doc, "missing-final-newline", "")
    # 3+ consecutive blank lines
    for m in re.finditer(r"\n\n\n\n+", text):
        rec(doc, "blank-run-3+", f"offset {m.start()}")
    # tabs anywhere
    if "\t" in text:
        for i, ln in enumerate(lines, 1):
            if "\t" in ln:
                rec(doc, "tab", f"{i}")

# B. dash conventions (prose only: count per form)
print("== dash-form census (prose occurrences) ==")
for form, pat in (("em-dash ' — '", " — "),
                  ("en-dash ' – '", " – "),
                  ("double-hyphen ' -- '", " -- "),
                  ("spaced-hyphen ' - '", " - ")):
    tot = 0
    per = []
    for doc in FORK_DOCS:
        n = count_in(doc, pat)
        if n:
            per.append(f"{doc.split('/')[-1]}:{n}")
            tot += n
    joined = ", ".join(per[:8]) + (" ..." if len(per) > 8 else "")
    print(f"  {form:<24} total {tot:4d}  |  {joined}")

# C. throughput-unit forms
print("== unit-form census ==")
for unit in ("tok/s", "tokens/s", " t/s", "toks/s", "tokens / s"):
    tot = sum(count_in(d, unit) for d in FORK_DOCS)
    print(f"  {unit!r:<12} total {tot}")

# D. certNN capitalization forms
print("== certNN form census ==")
for pat in ("cert32", "Cert32", "Cert 32", "CERT32"):
    tot = sum(count_in(d, pat) for d in FORK_DOCS)
    print(f"  {pat!r:<10} total {tot}")

# G. bare URLs (http(s) not inside markdown link/image syntax)
print("== bare-URL census ==")
for doc in FORK_DOCS:
    with open(doc, encoding="utf-8") as f:
        text = f.read()
    for m in re.finditer(r"(?<!\()\bhttps?://[^\s)\]]+", text):
        pre = text[max(0, m.start() - 2):m.start()]
        if pre.endswith("](") or pre.endswith("!"):
            continue
        rec(doc, "bare-url", f"{m.group(0)[:70]}")

# H. 'here' link text
print("== 'here' link-text census ==")
for doc in FORK_DOCS:
    with open(doc, encoding="utf-8") as f:
        text = f.read()
    for m in re.finditer(r"\[[hH]ere\]\(", text):
        rec(doc, "here-link", "")

print()
print("== mechanical hit census ==")
for kind in sorted(hits):
    print(f"  {kind:<24} {len(hits[kind])} hits")
    if len(hits[kind]) <= 12:
        for doc, detail in hits[kind]:
            print(f"      {doc:<42} {detail}")
print()
print(f"TOTAL_KINDS={len(hits)}")
