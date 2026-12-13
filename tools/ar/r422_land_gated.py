#!/usr/bin/env python3
"""r422_land_gated.py -- THE GATED LANDING: law 9 made mechanical.

Law 9 (CLAUDE.local.md): ``tools/check_currency.sh`` must exit 0 before
EVERY push, and every squash-merge to main reaches BOTH remotes. The r422
leg's own close-out slipped on the hand-built form -- a push CHAINED after
the gate in one shell command went out on a STALE gate -- and the r421
landing slipped on a hand-rebuilt merge command that dropped ``--body ""``
(a server-default body landed on the immutable main). So the recipe lives
here, in one tracked tool:

* every stage runs the standing gate trio (validate_docs, check_currency,
  leak_sweep) through this code and REFUSES on any non-zero rc or a
  missing success marker BEFORE a remote is contacted; no stage touches
  two remotes without the trio between (the gates are re-run, never
  remembered);
* no shell anywhere: git and gh are native executables reached through
  argv lists (an ABSOLUTE bash path for the two shell gates -- the
  bare-bash law: on Windows CreateProcess reaches the System32 WSL shim
  before the PATH), so no quoting layer sits between the message file and
  the merge;
* the squash form is the proven one, byte for byte:
  ``gh pr merge <N> --repo <slug> --squash -t <the one-line narrative>
  --body "" --match-head-commit <full sha>`` -- behind the three-way
  subject proof and in front of the LANDED GATE (ONE non-empty line, ZERO
  trailers, the subject sha256, the tree, the attribution markers, the
  commit identity);
* the gates certify COMMITTED bytes: every stage first refuses a tree with
  uncommitted tracked changes (the gates read the working tree).

Stages -- each at most ONE remote-writing action per gate run::

    gates                      the trio alone
    push-branch                gates -> push github -> gates -> push origin
    pr --title-file F          gates -> gh pr create (--body "")
    merge N --msg-file F       gates -> the three-way proof -> gh pr merge
                               -> the landed gate
    verify [--msg-file F]      the landed gate on github/main
    sync-main                  gates -> fetch github -> switch main ->
                               reset --hard github/main (a CLEAN tree is
                               required -- never an automatic stash) ->
                               gates -> push --force-with-lease origin main
    delete-branch B            gates -> delete on github -> gates -> delete
                               on origin -> delete locally
    selftest                   the sandbox rehearsal: bare remotes + a fake
                               gh, the full happy path and every refusal
                               arm (no real remote, no real gate, no
                               credential)

Law 3: the landed message is the SUBJECT ONLY -- zero trailers, zero
attribution lines; the message file is ONE line (no CR, no double quote,
no backslash, no control character -- nothing a native argv can mangle).
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile

TAG = "R422_LAND"
MAIN = "main"
REMOTES = ("github", "origin")  # github FIRST: a PR on a stale copy merges a SUBSET
MSG_MAX = 20000
TITLE_MAX = 250
MARKERS = ("co-authored", "generated with", "claude")
IDENT = "%an|%ae|%cn|%ce"
ARGV_ECHO = (
    "import hashlib,sys;"
    "print(hashlib.sha256(sys.argv[1].encode('utf-8')).hexdigest())"
)
REAL_GATES = (
    ("validate_docs", "py", "tools/validate_docs.py", "== validate_docs: 0 error(s)"),
    ("check_currency", "sh", "tools/check_currency.sh", "check_currency: clean ("),
    (
        "leak_sweep",
        "sh",
        "tools/leak_sweep.sh",
        "leak_sweep: clean (tracked + untracked + staged passes).",
    ),
)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SELFTEST_SUBJECT = (
    "feat(x): the sandbox landing -- `ticks` $HOME ! 'quoted' (parens) -> done"
)


class Refuse(Exception):
    """a stage refusal: nothing after the refusing check reached a remote"""


REDACT = []  # (text, replacement) pairs -- every line this tool prints passes them


def say(line):
    # THE PRINT FUNNEL: the one place this tool writes. Children echo their
    # own line ends here (a Windows child writes CRLF to a pipe) -- stripped,
    # so a captured record is LF-only by construction
    for old, new in REDACT:
        line = line.replace(old, new)
    sys.stdout.write(line.replace("\r", "") + "\n")
    sys.stdout.flush()


def run(argv, cwd, env=None, stdin=None, timeout=900):
    # stdin is closed unless bytes are supplied: no native call may wait
    # on this process's input
    kwargs = {"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}
    return subprocess.run(
        argv, cwd=cwd, env=env, capture_output=True, timeout=timeout, **kwargs
    )


def strict(proc):
    """git's own text: UTF-8 decoded strictly -- a mangled subject must
    raise, never pass as a replacement character"""
    return proc.stdout.decode("utf-8")


def loose(proc, stream="stdout"):
    return getattr(proc, stream).decode("utf-8", "replace").strip()


def git(cfg, *args, stdin=None, must=True):
    proc = run([cfg["git"]] + list(args), cwd=cfg["repo"], env=cfg["git_env"], stdin=stdin)
    if must and proc.returncode != 0:
        raise Refuse(
            "git {} failed rc={} :: {}".format(
                args[0], proc.returncode, loose(proc, "stderr")[:400]
            )
        )
    return proc


def rev(cfg, ref):
    return strict(git(cfg, "rev-parse", ref)).strip()


def subject_of(cfg, ref):
    return strict(git(cfg, "log", "-1", "--format=%s", ref)).rstrip("\n")


def current_branch(cfg):
    name = strict(git(cfg, "rev-parse", "--abbrev-ref", "HEAD")).strip()
    if name in ("", "HEAD"):
        raise Refuse("detached HEAD -- the stages run on the lane branch")
    return name


def lane(cfg):
    """the lane branch: never main, always a clean tracked tree"""
    name = current_branch(cfg)
    if name == MAIN:
        raise Refuse("main is not a lane branch (github main is PR-protected)")
    return name


def require_clean(cfg, untracked):
    mode = "normal" if untracked else "no"
    proc = git(cfg, "status", "--porcelain", "--untracked-files=" + mode)
    rows = [ln for ln in strict(proc).split("\n") if ln.strip()]
    if rows:
        raise Refuse(
            "uncommitted {} bytes -- the gates read the working tree and would certify "
            "what is not committed; commit or stash (BARE) first :: {}".format(
                "or untracked" if untracked else "tracked", "; ".join(rows[:6])
            )
        )


def read_line_file(path, what, limit):
    """the message law: ONE line, LF-only, nothing a native argv can mangle"""
    with open(path, "rb") as fh:
        data = fh.read()
    if b"\r" in data:
        raise Refuse("{} file carries a CR byte: {}".format(what, path))
    body = data[:-1] if data.endswith(b"\n") else data
    if b"\n" in body:
        raise Refuse("{} file is not ONE line: {}".format(what, path))
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Refuse("{} file is not UTF-8: {}".format(what, path)) from exc
    if not text.strip():
        raise Refuse("{} file is empty: {}".format(what, path))
    if text != text.strip():
        raise Refuse("{} file has leading or trailing whitespace: {}".format(what, path))
    if len(body) > limit:
        raise Refuse(
            "{} file is {} bytes, the limit is {}: {}".format(what, len(body), limit, path)
        )
    bad = sorted({c for c in text if ord(c) < 32 or ord(c) == 127 or c in '"\\'})
    if bad:
        raise Refuse(
            "{} file carries a character a native argv can mangle: {!r} {}".format(
                what, bad, path
            )
        )
    return text


def run_gates(cfg):
    """THE LAW-9 CORE: the standing trio, each rc checked and each success
    marker found in the gate's OWN output (an rc-0 without the marker is a
    gate that passed for the wrong reason); refuses on the first failure"""
    passed = []
    for name, argv, marker in cfg["gates"]:
        proc = run(argv, cwd=cfg["repo"], env=cfg["gate_env"], timeout=cfg["gate_timeout"])
        output = proc.stdout.decode("utf-8", "replace")
        ok = proc.returncode == 0 and marker in output
        tail = (output.strip() or loose(proc, "stderr")).split("\n")[-1]
        say("  gate {:<15} rc={} :: {}".format(name, proc.returncode, tail[:220]))
        if not ok:
            say(
                "  --- gate {} output tail:\n{}\n{}".format(
                    name, output.strip()[-4000:], loose(proc, "stderr")[-2000:]
                )
            )
            why = "" if proc.returncode else " -- its success marker is ABSENT from its output"
            raise Refuse("GATE_FAIL {} rc={}{}".format(name, proc.returncode, why))
        passed.append(name)
    return passed


def remote_sha(cfg, remote, name):
    """the sha a remote holds for a branch head, '' when it holds none"""
    proc = git(cfg, "ls-remote", remote, "refs/heads/" + name)
    first = strict(proc).split("\n")[0] if strict(proc).strip() else ""
    return first.split("\t")[0]


def gh(cfg, *args):
    return run(cfg["gh"] + list(args), cwd=cfg["repo"], env=cfg["gh_env"])


def gh_json(cfg, *args):
    proc = gh(cfg, *args)
    what = " ".join(args[:2])
    if proc.returncode != 0:
        raise Refuse(
            "gh {} failed rc={} :: {}".format(
                what, proc.returncode, loose(proc, "stderr")[:300]
            )
        )
    try:
        return json.loads(strict(proc))
    except ValueError as exc:
        raise Refuse("gh {} printed non-JSON output".format(what)) from exc


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def three_way_proof(cfg, subject, head):
    """the memory file's guard: the message file minus its newline == the
    branch commit's subject == what a native program receives as argv[1]
    -- three sha256 values, or no merge"""
    want = sha256(subject)
    have = subject_of(cfg, head)
    if sha256(have) != want:
        raise Refuse(
            "the three-way subject proof: the message file is not the branch commit's "
            "subject ({} vs {} bytes)".format(len(subject.encode("utf-8")), len(have.encode("utf-8")))
        )
    proc = run([cfg["py"], "-c", ARGV_ECHO, subject], cwd=cfg["repo"])
    if proc.returncode != 0 or loose(proc) != want:
        raise Refuse(
            "the three-way subject proof: the native argv round trip is not lossless "
            "for this subject"
        )
    return want


def landed_gate(cfg, subject, tree_want):
    """the gate ON THE LANDED COMMIT (github/main after a fetch): ONE
    non-empty line, ZERO trailers, the subject sha256, the tree, the
    attribution markers, the commit identity continuity with the parent"""
    git(cfg, "fetch", "github", MAIN)
    landed = rev(cfg, "github/" + MAIN)
    have = subject_of(cfg, landed)
    body = strict(git(cfg, "log", "-1", "--format=%B", landed))
    lines = [ln for ln in body.split("\n") if ln.strip()]
    trailers = [
        ln
        for ln in strict(git(cfg, "log", "-1", "--format=%(trailers:only)", landed)).split("\n")
        if ln.strip()
    ]
    marks = [m for m in MARKERS if m in body.lower()]
    tree = rev(cfg, landed + "^{tree}")
    ident = strict(git(cfg, "log", "-1", "--format=" + IDENT, landed)).strip()
    ident_prev = strict(git(cfg, "log", "-1", "--format=" + IDENT, landed + "^")).strip()
    problems = []
    if sha256(have) != sha256(subject):
        problems.append("the subject sha256 differs from the message file")
    if len(lines) != 1:
        problems.append("non-empty lines {} != 1".format(len(lines)))
    if trailers:
        problems.append("trailers {} != 0 ({})".format(len(trailers), trailers[0][:80]))
    if marks:
        problems.append("attribution markers present: {}".format(", ".join(marks)))
    if tree != tree_want:
        problems.append("the landed tree {} is not the lane tip's tree {}".format(tree, tree_want))
    if ident != ident_prev and not cfg["allow_identity_change"]:
        problems.append(
            "the commit identity (author/committer name and email) differs from the "
            "parent landing's"
        )
    if problems:
        raise Refuse(
            "the landed commit {} fails its gate: {}".format(landed, "; ".join(problems))
        )
    say(
        "  landed {} :: 1 line, 0 trailers, 0 markers, subject sha256 {}, tree {}".format(
            landed, sha256(have), tree
        )
    )
    return {"landed": landed, "tree": tree}


def stage_gates(cfg):
    passed = run_gates(cfg)
    say("{}_GATES_OK {}/{}".format(TAG, len(passed), len(cfg["gates"])))
    return passed


def stage_push_branch(cfg):
    """github FIRST, then the private origin -- the trio in front of EACH"""
    name = lane(cfg)
    require_clean(cfg, untracked=False)
    head = rev(cfg, "HEAD")
    for remote in REMOTES:
        run_gates(cfg)
        proc = git(cfg, "push", remote, name)
        say("  " + loose(proc, "stderr").replace("\n", " | ")[:300])
        held = remote_sha(cfg, remote, name)
        if held != head:
            raise Refuse("{} holds {} for {} after the push, the lane is {}".format(
                remote, held, name, head))
    say("{}_PUSH_OK branch={} head={} remotes={}".format(TAG, name, head, "+".join(REMOTES)))
    return head


def open_pr_number(cfg, name):
    found = gh_json(
        cfg,
        "pr", "list", "--repo", cfg["slug"], "--head", name, "--state", "open",
        "--json", "number",
    )
    return [int(row["number"]) for row in found]


def stage_pr(cfg, title_file):
    """gh pr create with an EMPTY body -- or the open PR that already exists
    (never a second one); the PR is verified to head THIS commit"""
    title = read_line_file(title_file, "PR title", TITLE_MAX)
    name = lane(cfg)
    require_clean(cfg, untracked=False)
    head = rev(cfg, "HEAD")
    numbers = open_pr_number(cfg, name)
    if numbers:
        if len(numbers) != 1:
            raise Refuse("{} open PRs head {} -- close all but one by hand".format(
                len(numbers), name))
        say("  an open PR already heads {}: #{} (never re-created)".format(name, numbers[0]))
    else:
        run_gates(cfg)
        proc = gh(
            cfg,
            "pr", "create", "--repo", cfg["slug"], "--base", MAIN, "--head", name,
            "--title", title, "--body", "",
        )
        if proc.returncode != 0:
            raise Refuse(
                "gh pr create failed rc={} :: {} {}".format(
                    proc.returncode, loose(proc)[:200], loose(proc, "stderr")[:300]
                )
            )
        say("  " + loose(proc))
        numbers = open_pr_number(cfg, name)
        if len(numbers) != 1:
            raise Refuse("the open-PR list for {} holds {} rows after creation".format(
                name, len(numbers)))
    number = numbers[0]
    view = gh_json(
        cfg,
        "pr", "view", str(number), "--repo", cfg["slug"],
        "--json", "number,state,title,body,baseRefName,headRefName,headRefOid",
    )
    want = {"state": "OPEN", "title": title, "body": "", "baseRefName": MAIN,
            "headRefName": name, "headRefOid": head}
    wrong = ["{}={!r}".format(k, view.get(k)) for k, v in want.items() if view.get(k) != v]
    if wrong:
        raise Refuse("PR #{} is not the lane's PR: {}".format(number, "; ".join(wrong)))
    say("{}_PR_OK number={} head={} body_bytes=0".format(TAG, number, head))
    return number


def stage_merge(cfg, number, msg_file):
    """the proven squash form, behind the three-way subject proof and in
    front of the landed gate"""
    subject = read_line_file(msg_file, "commit message", MSG_MAX)
    name = lane(cfg)
    require_clean(cfg, untracked=False)
    head = rev(cfg, "HEAD")
    want = three_way_proof(cfg, subject, head)
    run_gates(cfg)
    view = gh_json(
        cfg,
        "pr", "view", str(number), "--repo", cfg["slug"],
        "--json", "number,state,baseRefName,headRefName,headRefOid,body",
    )
    if view["state"] != "OPEN":
        raise Refuse("PR #{} is {}".format(number, view["state"]))
    if view["headRefOid"] != head or view["headRefName"] != name:
        raise Refuse(
            "PR #{} heads {}@{} -- the lane is {}@{}".format(
                number, view["headRefName"], view["headRefOid"][:12], name, head[:12]
            )
        )
    if view["baseRefName"] != MAIN or view["body"] != "":
        raise Refuse("PR #{} must target {} with an EMPTY body".format(number, MAIN))
    held = remote_sha(cfg, "github", name)
    if held != head:
        raise Refuse("github holds {} for {} -- push-branch first".format(held, name))
    argv = cfg["gh"] + [
        "pr", "merge", str(number), "--repo", cfg["slug"], "--squash",
        "-t", subject, "--body", "", "--match-head-commit", head,
    ]
    if "--body" not in argv or argv[argv.index("--body") + 1] != "":
        raise Refuse("the --body flag is not on the merge command line")  # by construction
    say(
        "  merging: gh pr merge {} --repo {} --squash -t <{} bytes> --body '' "
        "--match-head-commit {}".format(number, cfg["slug"], len(subject.encode("utf-8")), head)
    )
    proc = run(argv, cwd=cfg["repo"], env=cfg["gh_env"], timeout=1800)
    if proc.returncode != 0:
        # the fourth trap: a 504 from the merge call is not a failed merge
        state = gh_json(
            cfg, "pr", "view", str(number), "--repo", cfg["slug"],
            "--json", "state,mergeCommit",
        )
        if state["state"] != "MERGED":
            raise Refuse(
                "gh pr merge failed rc={} :: {} {}".format(
                    proc.returncode, loose(proc)[:200], loose(proc, "stderr")[:300]
                )
            )
        say(
            "  note: the merge call returned rc={} but the PR is MERGED server-side "
            "(the 504 class -- verified, not retried)".format(proc.returncode)
        )
    facts = landed_gate(cfg, subject, rev(cfg, head + "^{tree}"))
    say(
        "{}_MERGE_OK number={} landed={} subject_sha256={}".format(
            TAG, number, facts["landed"], want
        )
    )
    return facts


def stage_verify(cfg, msg_file):
    name = lane(cfg)
    head = rev(cfg, "HEAD")
    subject = read_line_file(msg_file, "commit message", MSG_MAX) if msg_file else subject_of(
        cfg, head
    )
    facts = landed_gate(cfg, subject, rev(cfg, head + "^{tree}"))
    say("{}_VERIFY_OK landed={} branch={}".format(TAG, facts["landed"], name))
    return facts


def stage_sync_main(cfg):
    """the law-9 realignment: local main == github/main (the squash), then
    the SAME commit to the private origin under a lease"""
    lane(cfg)
    require_clean(cfg, untracked=True)
    head = rev(cfg, "HEAD")
    facts = landed_gate(cfg, subject_of(cfg, head), rev(cfg, head + "^{tree}"))
    run_gates(cfg)
    git(cfg, "fetch", "github", MAIN)
    git(cfg, "fetch", "origin", MAIN)
    old_origin = rev(cfg, "refs/remotes/origin/" + MAIN)
    if old_origin != remote_sha(cfg, "origin", MAIN):
        raise Refuse("origin/main moved under the fetch -- run the stage again")
    # local main must not carry commits github/main lacks: the reset must
    # never be the thing that discards them
    if git(cfg, "merge-base", "--is-ancestor", MAIN, "github/" + MAIN, must=False).returncode:
        raise Refuse("local main carries commits github/main lacks -- reconcile it by hand")
    git(cfg, "switch", MAIN)
    git(cfg, "reset", "--hard", "--quiet", "github/" + MAIN)
    if rev(cfg, "HEAD") != facts["landed"]:
        raise Refuse("local main is {} after the reset, the landing is {}".format(
            rev(cfg, "HEAD"), facts["landed"]))
    run_gates(cfg)
    git(cfg, "push", "--force-with-lease=refs/heads/{}:{}".format(MAIN, old_origin), "origin", MAIN)
    if remote_sha(cfg, "origin", MAIN) != facts["landed"]:
        raise Refuse("origin/main does not hold the landed commit after the push")
    say("{}_SYNC_OK main={} on github, origin and locally".format(TAG, facts["landed"]))
    return facts


def stage_delete_branch(cfg, name):
    """post-landing cleanup, the content verified landed first: the lane
    branch on github, on origin, locally (-D is correct after a squash --
    the lane commit is non-ancestral by design)"""
    if name == MAIN:
        raise Refuse("main is never deleted")
    if current_branch(cfg) != MAIN:
        raise Refuse("on {} -- sync-main first (the tool deletes from main only)".format(
            current_branch(cfg)))
    require_clean(cfg, untracked=True)
    tip = rev(cfg, "refs/heads/" + name)
    facts = landed_gate(cfg, subject_of(cfg, tip), rev(cfg, tip + "^{tree}"))
    if rev(cfg, "HEAD") != facts["landed"]:
        raise Refuse("local main is not the landed commit -- sync-main first")
    for remote in REMOTES:
        if not remote_sha(cfg, remote, name):
            say("  {} holds no {} -- nothing to delete there".format(remote, name))
            continue
        run_gates(cfg)
        proc = git(cfg, "push", remote, "--delete", name)
        say("  " + loose(proc, "stderr").replace("\n", " | ")[:300])
        if remote_sha(cfg, remote, name):
            raise Refuse("{} still holds {} after the deletion".format(remote, name))
    git(cfg, "branch", "-D", name)
    say("{}_DELETE_OK branch={} gone on github, origin and locally".format(TAG, name))
    return name


def find_bash(git_exe):
    """an ABSOLUTE GNU bash path, never the bare name (the bare-bash law),
    proven by its own --version; ARC_BASH may name one"""
    cands = [os.environ.get("ARC_BASH"), shutil.which("bash")]
    root = git_exe
    for _ in range(3):
        root = os.path.dirname(root) if root else None
        if root:
            cands.append(os.path.join(root, "usr", "bin", "bash.exe"))
    if os.environ.get("EXEPATH"):
        cands.append(os.path.join(os.environ["EXEPATH"], "usr", "bin", "bash.exe"))
    for cand in cands:
        if not cand or not os.path.isfile(cand):
            continue
        proc = run([cand, "--version"], cwd=REPO, timeout=60)
        if proc.returncode == 0 and b"GNU bash" in proc.stdout:
            return cand
    raise Refuse("no GNU bash found for the shell gates (ARC_BASH may name one)")


def repo_slug(git_exe):
    proc = run([git_exe, "remote", "get-url", "github"], cwd=REPO)
    url = loose(proc)
    m = re.match(
        r"^(?:https://(?:[^@/]+@)?github\.com/|git@github\.com:)"
        r"([^/]+)/([^/]+?)(?:\.git)?/?$",
        url,
    )
    if proc.returncode != 0 or not m:
        raise Refuse("the github remote is not a GitHub URL this tool can read: {!r}".format(url))
    return "{}/{}".format(m.group(1), m.group(2))


def real_cfg():
    git_exe, gh_exe = shutil.which("git"), shutil.which("gh")
    if not git_exe or not gh_exe:
        raise Refuse(
            "git and gh must both resolve on the PATH (git={!r}, gh={!r})".format(git_exe, gh_exe)
        )
    proc = run([gh_exe, "--version"], cwd=REPO, timeout=120)
    if proc.returncode != 0:
        raise Refuse("gh --version failed rc={}".format(proc.returncode))
    say("  " + loose(proc).split("\n")[0])
    bash = find_bash(git_exe)
    say("  bash: " + bash)
    cfg = {
        "repo": REPO,
        "git": git_exe,
        "git_env": None,
        "gh": [gh_exe],
        "gh_env": None,
        "slug": repo_slug(git_exe),
        "py": sys.executable,
        "gates": [],
        "gate_env": None,
        "gate_timeout": 1800,
        "allow_identity_change": False,
    }
    say("  repo: " + cfg["slug"])
    for name, kind, path, marker in REAL_GATES:
        if not os.path.isfile(os.path.join(REPO, path)):
            raise Refuse("the gate script is missing: " + path)
        cfg["gates"].append((name, [sys.executable if kind == "py" else bash, path], marker))
    return cfg


FAKE_GH = r'''#!/usr/bin/env python3
"""the r422 landing selftest's fake gh: a PR registry plus a GitHub-like
squash on a bare repository, argv for argv (what the tool passed is what
this sees). Every call is logged to calls.log. FAKE_GH_HOME holds the
layout; three flag files arm the traps the real server has served before:
do_504 (the merge succeeds, the call returns non-zero), drop_body (the
--body flag is ignored: the SERVER-DEFAULT squash body lands) and other_id
(the squash commit carries a different committer identity)."""
import json
import os
import subprocess
import sys

home = os.environ["FAKE_GH_HOME"]
bare = os.path.join(home, "github.git")
prs = os.path.join(home, "prs")
args = sys.argv[1:]
with open(os.path.join(home, "calls.log"), "a", encoding="utf-8", newline="\n") as fh:
    fh.write(json.dumps(args) + "\n")


def git(*args, stdin=None, env=None):
    return subprocess.run(
        ["git", "--git-dir=" + bare] + list(args), input=stdin, capture_output=True, env=env
    )


def out(*args):
    return git(*args).stdout.decode("utf-8").strip()


def die(message):
    sys.stderr.write("fake gh: " + message + "\n")
    sys.exit(1)


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default


def flag(name):
    return os.path.exists(os.path.join(home, name))


def load(number):
    with open(os.path.join(prs, str(number) + ".json"), encoding="utf-8") as fh:
        return json.load(fh)


def save(record):
    with open(
        os.path.join(prs, str(record["number"]) + ".json"), "w", encoding="utf-8", newline="\n"
    ) as fh:
        json.dump(record, fh)


if args[:2] == ["pr", "list"]:
    head, state = opt("--head"), opt("--state", "open")
    found = []
    for fn in sorted(os.listdir(prs), key=lambda n: int(n[:-5])):
        rec = load(int(fn[:-5]))
        if rec["headRefName"] == head and rec["state"] == state.upper():
            found.append({"number": rec["number"]})
    print(json.dumps(found))
    sys.exit(0)

if args[:2] == ["pr", "view"]:
    rec = load(int(args[2]))
    print(json.dumps({key: rec[key] for key in opt("--json").split(",")}))
    sys.exit(0)

if args[:2] == ["pr", "create"]:
    head = opt("--head")
    sha = out("rev-parse", "refs/heads/" + head)
    if not sha:
        die("the head branch is not on the remote: " + head)
    numbers = [int(fn[:-5]) for fn in os.listdir(prs)]
    number = max(numbers) + 1 if numbers else 1
    rec = {
        "number": number,
        "headRefName": head,
        "headRefOid": sha,
        "title": opt("--title"),
        "baseRefName": opt("--base"),
        "body": opt("--body") if "--body" in args else None,
        "state": "OPEN",
        "mergeCommit": None,
    }
    save(rec)
    print("https://github.com/" + str(opt("--repo")) + "/pull/" + str(number))
    sys.exit(0)

if args[:2] == ["pr", "merge"]:
    rec = load(int(args[2]))
    if rec["state"] != "OPEN":
        die("the pull request is already " + rec["state"])
    if "--squash" not in args:
        die("only the squash method is modelled")
    if opt("--match-head-commit") != rec["headRefOid"]:
        die("the head ref does not match the pull request head")
    title = opt("-t") or rec["title"]
    if "--body" in args and not flag("drop_body"):
        body = opt("--body")
    else:
        # the SERVER-DEFAULT squash body: the commit list, a rule, the
        # auto-appended unlinked-author trailer (the PR #408 landed form)
        line = git("log", "-1", "--format=%s", rec["headRefOid"]).stdout.decode("utf-8").strip()
        body = "* " + line + "\n\n---------\n\nCo-authored-by: Fake Author <fake@example.invalid>"
    message = title + ("\n\n" + body if body else "")
    tree = out("rev-parse", rec["headRefOid"] + "^{tree}")
    old = out("rev-parse", "refs/heads/main")
    env = dict(os.environ)
    if flag("other_id"):
        env["GIT_COMMITTER_NAME"] = env["GIT_AUTHOR_NAME"] = "Someone Else"
    made = git("commit-tree", tree, "-p", old, stdin=message.encode("utf-8"), env=env)
    if made.returncode != 0:
        die("commit-tree failed: " + made.stderr.decode("utf-8", "replace"))
    new = made.stdout.decode("utf-8").strip()
    if git("update-ref", "refs/heads/main", new, old).returncode != 0:
        die("update-ref failed")
    rec["state"], rec["mergeCommit"] = "MERGED", {"oid": new}
    save(rec)
    if flag("do_504"):
        sys.stderr.write("HTTP 504 Gateway Timeout (fake)\n")
        sys.exit(1)
    sys.exit(0)

die("unsupported: " + repr(args))
'''

STUB = (
    "import sys\n"
    "open(sys.argv[1], 'a').write(sys.argv[3] + '\\n')\n"
    "print('stub gate ok ' + sys.argv[3])\n"
    "sys.exit(int(sys.argv[2]))\n"
)


def _stub_gates(cfg, argv, rc):
    cfg["gates"] = [
        (name, argv + [str(rc), name], "stub gate ok " + name)
        for name in ("validate_docs", "check_currency", "leak_sweep")
    ]


def _sandbox(tag):
    """a throwaway world: two bare remotes, a work clone on main, a stub
    gate trio, the fake gh -- nothing in it is real"""
    git_exe = shutil.which("git")
    tmp = tempfile.mkdtemp(prefix="r422land_" + tag + "_")
    ident = {
        "GIT_AUTHOR_NAME": "Landing Selftest",
        "GIT_AUTHOR_EMAIL": "selftest@example.invalid",
        "GIT_COMMITTER_NAME": "Landing Selftest",
        "GIT_COMMITTER_EMAIL": "selftest@example.invalid",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    env = dict(os.environ, FAKE_GH_HOME=tmp, **ident)
    github, origin = os.path.join(tmp, "github.git"), os.path.join(tmp, "origin.git")
    work = os.path.join(tmp, "work")
    os.makedirs(os.path.join(tmp, "prs"))

    def g(*args, cwd=None):
        proc = run([git_exe] + list(args), cwd=cwd or work, env=env)
        if proc.returncode != 0:
            raise AssertionError(
                "sandbox git {} failed: {}".format(args[0], loose(proc, "stderr"))
            )
        return loose(proc)

    for bare in (github, origin):
        g("init", "--quiet", "--bare", "-b", MAIN, bare, cwd=tmp)
    g("init", "--quiet", "-b", MAIN, work, cwd=tmp)
    _put(os.path.join(work, "a.txt"), "one\n")
    g("add", ".")
    g("commit", "--quiet", "-m", "c1: the sandbox base")
    g("remote", "add", "github", github)
    g("remote", "add", "origin", origin)
    g("push", "--quiet", "github", MAIN)
    g("push", "--quiet", "origin", MAIN)
    _put(os.path.join(tmp, "fake_gh.py"), FAKE_GH)
    cfg = {
        "repo": work,
        "git": git_exe,
        "git_env": env,
        "gh": [sys.executable, os.path.join(tmp, "fake_gh.py")],
        "gh_env": env,
        "slug": "sandbox/fake",
        "py": sys.executable,
        "gates": [],
        "gate_env": None,
        "gate_timeout": 300,
        "allow_identity_change": False,
    }
    _stub_gates(cfg, [sys.executable, "-c", STUB, os.path.join(tmp, "gate.log")], 0)
    return cfg, tmp, g


def _put(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _lane(cfg, g, name):
    """a lane branch with one commit carrying the selftest subject"""
    g("switch", "--quiet", "-c", name)
    _put(os.path.join(cfg["repo"], name.replace("/", "_") + ".txt"), name + "\n")
    g("add", ".")
    g("commit", "--quiet", "-m", SELFTEST_SUBJECT)
    return g("rev-parse", "HEAD")


def _calls(tmp):
    with open(os.path.join(tmp, "calls.log"), encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _bare_main_body(cfg, tmp):
    proc = run(
        [cfg["git"], "--git-dir", os.path.join(tmp, "github.git"), "log", "-1", "--format=%B",
         MAIN],
        cwd=tmp,
        env=cfg["git_env"],
    )
    return strict(proc)


def _rmtree(path):
    # git's object files are read-only: chmod before the sweep (Windows)
    for root, _dirs, names in os.walk(path):
        for name in names:
            full = os.path.join(root, name)
            with contextlib.suppress(OSError):
                os.chmod(full, stat.S_IWRITE | stat.S_IREAD)
    shutil.rmtree(path, ignore_errors=True)


def selftest():
    """the rehearsal: the happy path end to end and every refusal arm, in
    throwaway sandboxes; an arm that does not refuse fails the selftest"""
    worlds = []
    arms = [0]

    def passed(name):
        arms[0] += 1
        say("  S{:<2} PASS {}".format(arms[0], name))

    def refused(cfg, name, fn, *args, needle=""):
        try:
            fn(cfg, *args)
        except Refuse as exc:
            if needle not in str(exc):
                raise AssertionError(
                    "{}: refused for the wrong reason: {}".format(name, exc)
                ) from exc
            passed(name + " :: " + str(exc)[:170])
            return
        raise AssertionError("did not refuse: " + name)

    def check(ok, name):
        if not ok:
            raise AssertionError("check failed: " + name)
        passed(name)

    def law_reader(_cfg, path, what, limit):
        return read_line_file(path, what, limit)

    def lines(path):
        with open(path, encoding="utf-8") as fh:
            return [ln for ln in fh.read().split("\n") if ln.strip()]

    # ---- world A: the happy path and the refusal arms around it
    cfg, tmp, g = _sandbox("a")
    worlds.append(tmp)
    REDACT.append((tmp, "<sandbox-a>"))
    gate_log = os.path.join(tmp, "gate.log")
    head = _lane(cfg, g, "feat/x")
    title = os.path.join(tmp, "title.txt")
    msg = os.path.join(tmp, "msg.txt")
    _put(title, "feat(x): the sandbox landing\n")
    _put(msg, SELFTEST_SUBJECT + "\n")
    check(remote_sha(cfg, "github", MAIN) == remote_sha(cfg, "origin", MAIN), "the base is on both remotes")

    stage_gates(cfg)
    passed("the trio alone: 3/3")
    _stub_gates(cfg, [sys.executable, "-c", STUB, gate_log], 1)
    refused(cfg, "a failing gate refuses the gates stage", stage_gates,
            needle="GATE_FAIL validate_docs rc=1")
    refused(cfg, "push-branch under a failing gate refuses BEFORE any remote", stage_push_branch,
            needle="GATE_FAIL validate_docs rc=1")
    check(not remote_sha(cfg, "github", "feat/x") and not remote_sha(cfg, "origin", "feat/x"),
          "... and neither remote was contacted")
    _stub_gates(cfg, [sys.executable, "-c", STUB, gate_log], 0)
    before = len(lines(gate_log))
    stage_push_branch(cfg)
    passed("push-branch: github first, then origin, both verified at the lane head")
    check(len(lines(gate_log)) - before == 6, "... the trio ran before EACH push (6 gate runs)")

    _put(title, "two\nlines\n")
    refused(cfg, "pr: a two-line title", stage_pr, title, needle="not ONE line")
    _put(title, 'a "quoted" title\n')
    refused(cfg, "pr: a title with a double quote", stage_pr, title, needle="mangle")
    _put(title, "feat(x): the sandbox landing\n")
    number = stage_pr(cfg, title)
    create = [c for c in _calls(tmp) if c[:2] == ["pr", "create"]]
    check(len(create) == 1 and create[0][create[0].index("--body") + 1] == "",
          "pr: --body '' on the argv and an EMPTY body on the record")
    check(stage_pr(cfg, title) == number and
          len([c for c in _calls(tmp) if c[:2] == ["pr", "create"]]) == 1,
          "pr: a second call reuses the open PR, never a second one")

    _put(msg, "two\nlines\n")
    refused(cfg, "merge: a two-line message", stage_merge, number, msg, needle="not ONE line")
    _put(msg, SELFTEST_SUBJECT + "\r\n")
    refused(cfg, "merge: a CR byte in the message", stage_merge, number, msg, needle="CR byte")
    _put(msg, "a different one-line subject\n")
    refused(cfg, "merge: the three-way proof -- the message is not the branch subject",
            stage_merge, number, msg, needle="three-way")
    _put(msg, SELFTEST_SUBJECT + "\n")
    # the same subject on a NEW commit: the three-way proof passes, so the
    # refusal must come from the PR-head check itself
    g("commit", "--quiet", "--allow-empty", "-m", SELFTEST_SUBJECT)
    refused(cfg, "merge: the lane moved past the PR head", stage_merge, number, msg,
            needle="heads feat/x")
    g("reset", "--hard", "--quiet", "HEAD~1")
    check(g("rev-parse", "HEAD") == head, "... and the lane is back at its head")
    _put(os.path.join(tmp, "do_504"), "")
    facts = stage_merge(cfg, number, msg)
    passed("merge under the 504 trap: verified MERGED, not retried; the landed gate green")
    merge = [c for c in _calls(tmp) if c[:2] == ["pr", "merge"]][0]
    check(merge[merge.index("--body") + 1] == "" and merge[merge.index("--match-head-commit") + 1]
          == head, "merge: --body '' and --match-head-commit <the lane head> on the argv")
    body = _bare_main_body(cfg, tmp)
    check(len([ln for ln in body.split("\n") if ln.strip()]) == 1 and
          SELFTEST_SUBJECT in body, "the bare main holds the subject and nothing else (independent read)")
    stage_verify(cfg, msg)
    passed("verify: the landed gate green on github/main")

    _put(os.path.join(cfg["repo"], "held.txt"), "untracked\n")
    refused(cfg, "sync-main: a dirty tree is refused, never auto-stashed", stage_sync_main,
            needle="uncommitted or untracked")
    os.remove(os.path.join(cfg["repo"], "held.txt"))
    before = len(lines(gate_log))
    stage_sync_main(cfg)
    passed("sync-main: local main == github/main == origin/main == the landed commit")
    check(len(lines(gate_log)) - before == 6, "... the trio before the reset and again before the push")
    check(current_branch(cfg) == MAIN and remote_sha(cfg, "origin", MAIN) == facts["landed"],
          "... on main, the private origin holding the landing")

    refused(cfg, "delete-branch: main is never deleted", stage_delete_branch, MAIN,
            needle="never deleted")
    g("switch", "--quiet", "-c", "feat/z")
    _put(os.path.join(cfg["repo"], "z.txt"), "z\n")
    g("add", ".")
    g("commit", "--quiet", "-m", "a commit main does not carry")
    g("switch", "--quiet", MAIN)
    refused(cfg, "delete-branch: a branch main does not carry", stage_delete_branch, "feat/z",
            needle="fails its gate")
    g("branch", "-D", "feat/z")
    stage_delete_branch(cfg, "feat/x")
    check(not remote_sha(cfg, "github", "feat/x") and not remote_sha(cfg, "origin", "feat/x"),
          "delete-branch: gone on both remotes")
    check(git(cfg, "rev-parse", "--verify", "--quiet", "refs/heads/feat/x", must=False).returncode
          != 0, "... and locally")

    # ---- world B: the SEVENTH TRAP -- a server-default body must not pass
    cfg, tmp, g = _sandbox("b")
    worlds.append(tmp)
    REDACT.append((tmp, "<sandbox-b>"))
    _lane(cfg, g, "feat/y")
    title, msg = os.path.join(tmp, "title.txt"), os.path.join(tmp, "msg.txt")
    _put(title, "feat(y): the seventh trap\n")
    _put(msg, SELFTEST_SUBJECT + "\n")
    stage_push_branch(cfg)
    number = stage_pr(cfg, title)
    _put(os.path.join(tmp, "drop_body"), "")
    refused(cfg, "the SEVENTH TRAP: a server-default body lands and the landed gate refuses it",
            stage_merge, number, msg, needle="fails its gate")
    check("Co-authored-by" in _bare_main_body(cfg, tmp),
          "... the sandbox main really carries the trailer (the gate did not pass vacuously)")

    # ---- world C: the identity arm and its explicit override
    cfg, tmp, g = _sandbox("c")
    worlds.append(tmp)
    REDACT.append((tmp, "<sandbox-c>"))
    head = _lane(cfg, g, "feat/w")
    title, msg = os.path.join(tmp, "title.txt"), os.path.join(tmp, "msg.txt")
    _put(title, "feat(w): the identity arm\n")
    _put(msg, SELFTEST_SUBJECT + "\n")
    stage_push_branch(cfg)
    number = stage_pr(cfg, title)
    _put(os.path.join(tmp, "other_id"), "")
    refused(cfg, "a squash under another committer identity is refused", stage_merge, number, msg,
            needle="identity")
    cfg["allow_identity_change"] = True
    landed_gate(cfg, SELFTEST_SUBJECT, rev(cfg, head + "^{tree}"))
    passed("... and the explicit --allow-identity-change admits it")

    # ---- the message law, on the file reader itself
    cfg, tmp, g = _sandbox("d")
    worlds.append(tmp)
    REDACT.append((tmp, "<sandbox-d>"))
    for text, needle in (
        ("\n", "empty"),
        (" padded \n", "whitespace"),
        ('say "hi"\n', "mangle"),
        ("back\\slash\n", "mangle"),
        ("tab\there\n", "mangle"),
        ("x" * (TITLE_MAX + 1) + "\n", "the limit is"),
    ):
        _put(os.path.join(tmp, "law.txt"), text)
        refused(cfg, "the message law: " + needle, law_reader, os.path.join(tmp, "law.txt"),
                "law", TITLE_MAX, needle=needle)
    _put(os.path.join(tmp, "law.txt"), SELFTEST_SUBJECT)  # no trailing newline is legal
    check(read_line_file(os.path.join(tmp, "law.txt"), "law", TITLE_MAX) == SELFTEST_SUBJECT,
          "the message law: one line without a trailing newline reads whole")

    # ---- the print funnel: a sandbox path never leaves this tool un-redacted
    real, sink = sys.stdout, io.StringIO()
    sys.stdout = sink
    try:
        say("refused at " + worlds[0] + os.sep + "title.txt\r [a child's line end]")
    finally:
        sys.stdout = real
    check(
        worlds[0] not in sink.getvalue()
        and "<sandbox-a>" in sink.getvalue()
        and "\r" not in sink.getvalue()
        and sink.getvalue().count("\n") == 1,
        "the print funnel redacts every sandbox path and strips CR bytes "
        "(an identity-free, LF-only record)",
    )

    for tmp in worlds:
        _rmtree(tmp)
    check(not any(os.path.exists(p) for p in worlds), "the sandboxes are gone")
    say("{}_SELFTEST_OK arms={}".format(TAG, arms[0]))
    return 0


STAGES = {
    "gates": lambda cfg, ns: stage_gates(cfg),
    "push-branch": lambda cfg, ns: stage_push_branch(cfg),
    "pr": lambda cfg, ns: stage_pr(cfg, ns.title_file),
    "merge": lambda cfg, ns: stage_merge(cfg, ns.number, ns.msg_file),
    "verify": lambda cfg, ns: stage_verify(cfg, ns.msg_file),
    "sync-main": lambda cfg, ns: stage_sync_main(cfg),
    "delete-branch": lambda cfg, ns: stage_delete_branch(cfg, ns.name),
}


def main(argv):
    # LF-only output by construction: a redirected text-mode stdout on
    # Windows writes CRLF, and a banked record must be LF-pure
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", newline="\n")
    ap = argparse.ArgumentParser(
        description="the gated landing (law 9 made mechanical) -- see the module docstring"
    )
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("gates")
    sub.add_parser("push-branch")
    p = sub.add_parser("pr")
    p.add_argument("--title-file", required=True)
    p = sub.add_parser("merge")
    p.add_argument("number", type=int)
    p.add_argument("--msg-file", required=True)
    p = sub.add_parser("verify")
    p.add_argument("--msg-file")
    sub.add_parser("sync-main")
    p = sub.add_parser("delete-branch")
    p.add_argument("name", nargs="?")
    sub.add_parser("selftest")
    for name in ("verify", "sync-main", "delete-branch"):
        sub.choices[name].add_argument("--allow-identity-change", action="store_true")
    ns = ap.parse_args(argv)
    if ns.stage == "selftest":
        return selftest()
    cfg = real_cfg()
    cfg["allow_identity_change"] = getattr(ns, "allow_identity_change", False)
    if ns.stage == "delete-branch" and not ns.name:
        raise Refuse("delete-branch needs the lane branch name")
    marker = ns.stage.replace("-", "_").upper()
    try:
        STAGES[ns.stage](cfg, ns)
    except Refuse as exc:
        say("{}_{}_REFUSED {}".format(TAG, marker, exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
