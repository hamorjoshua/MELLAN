"""Refresh MELLAN's offline snapshot of WARD's shared engraving code."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "shared.lock.json"
SOURCE = "https://github.com/hamorjoshua/WARD.git"
FILES = (
    "engraving_form.py", "models/yunet.onnx", "models/yunet.txt", "models/README.md",
    "engraving_core.py", "engraving_svg.py", "docs/ENGRAVING_ALGORITHMS.md",
    "tests/browser.py", "tests/test_studio.py", "tests/test_render_edges.py", "web/app.js", "web/build.py",
    "web/engine.py", "web/index.html", "web/make_icons.py", "web/preview.js",
    "web/regions.js", "web/styles.css", "web/sw.js", "web/worker.js",
)


def hashes(files):
    return {path: hashlib.sha256(data).hexdigest() for path, data in files.items()}


def check(*, updating=False):
    lock = json.loads(LOCK.read_text())
    actual = hashes({name: (ROOT / name).read_bytes() for name in FILES
                     if (ROOT / name).is_file()})
    changed = {name for name in set(FILES) | lock["files"].keys()
               if name not in actual or actual[name] != lock["files"].get(name)}
    if updating:
        # A newly allowlisted path can be created if the destination is free.
        changed -= {name for name in FILES if name not in lock["files"]
                    and not (ROOT / name).exists() and not (ROOT / name).is_symlink()}
    if changed:
        raise SystemExit("Shared files differ from WARD " + lock["commit"] + "\n"
                         + "\n".join(sorted(changed)) + "\nMake shared changes in WARD first.")
    return lock


def snapshot(repository, revision):
    def git(*args):
        return subprocess.check_output(["git", "-C", repository, *args])

    commit = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    return commit, {name: git("show", f"{commit}:{name}") for name in FILES}


def update(repository=None):
    # Read an immutable Git tree, ignoring uncommitted edits. Never execute
    # fetched code. Only the allowlisted paths above may be updated.
    old = check(updating=True)
    if repository:
        commit, files = snapshot(repository, "HEAD")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "--bare", "-q", tmp], check=True)
            subprocess.run(["git", "-C", tmp, "fetch", "-q", "--no-tags",
                            "--depth=1", SOURCE, "refs/heads/main"], check=True)
            commit, files = snapshot(tmp, "FETCH_HEAD")
    new = {"commit": commit, "files": hashes(files)}
    if new["files"] == old["files"]:
        print("Shared files are current.")
        return
    for name, data in files.items():
        if old["files"].get(name) != new["files"][name]:
            print(name)
            (ROOT / name).write_bytes(data)
    LOCK.write_text(json.dumps(new, indent=2) + "\n")
    print(f"Updated from WARD {commit}. Review the diff and run the tests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="verify the local snapshot offline")
    action.add_argument("--update", action="store_true", help="refresh from WARD main")
    action.add_argument("--from-repo", type=Path, metavar="WARD", help="refresh from a local WARD HEAD")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        update(args.from_repo)
