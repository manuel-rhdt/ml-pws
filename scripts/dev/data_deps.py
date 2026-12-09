"""List the data files the reproduction targets use, and which of them git does not track.

Run it as `make data-deps` (every data file used, tracked or not) or `make non-git-deps`
(only those git does not track).  The Makefile passes the lists so they cannot drift from
the targets.  Each file is shown with its git status and whether it is on disk here:

  input data           observed data and result databases, passed as-is (--static)
  generated datasets   the HDF5 inputs.  Rebuild one with `make <path>`.
  checkpoints          model weights (*.ckpt) are gitignored.  The neuron pipeline
                       names them by glob in the Makefile; a finished benchmark run
                       records the ones it used in its result JSON ("checkpoint",
                       "checkpoints", "checkpoint_path").  Restoring one means
                       retraining or copying it from an archive.

Only the standard library is needed.  The exit status is 0 whatever is missing; pass
--missing-only to see just the gaps.
"""

import argparse
import glob
import json
import subprocess
from pathlib import Path


def tracked_files(root: Path) -> set[str]:
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True,
                         capture_output=True).stdout
    return {p for p in out.decode().split("\0") if p}


def relative(path: str, root: Path) -> str:
    """Repo-relative form of a path; absolute paths from another machine are cut at
    the `experiments/` directory they were recorded under."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        if "experiments" not in p.parts:
            return p.as_posix()
        last = len(p.parts) - 1 - p.parts[::-1].index("experiments")
        return Path(*p.parts[last:]).as_posix()


def checkpoint_values(node):
    """Yield every *.ckpt path stored under a checkpoint-like key of a loaded JSON."""
    if isinstance(node, dict):
        for key, value in node.items():
            if "checkpoint" in key.lower():
                yield from _strings(value)
            else:
                yield from checkpoint_values(value)
    elif isinstance(node, list):
        for item in node:
            yield from checkpoint_values(item)


def _strings(value):
    if isinstance(value, str):
        if value.endswith(".ckpt") and "*" not in value:
            yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def recorded_checkpoints(root: Path) -> dict[str, str]:
    """{checkpoint path: a result JSON that names it} for every JSON under experiments/."""
    found: dict[str, str] = {}
    for f in sorted(glob.glob(str(root / "experiments" / "**" / "*.json"), recursive=True)):
        rel_f = Path(f).relative_to(root).as_posix()
        if rel_f.startswith("experiments/archive/"):
            continue
        try:
            data = json.loads(Path(f).read_text())
        except (OSError, ValueError):
            continue
        for ckpt in checkpoint_values(data):
            found.setdefault(relative(ckpt, root), rel_f)
    return found


def size(path: Path) -> int | None:
    return path.stat().st_size if path.is_file() else None


def human(n: int | None) -> str:
    if n is None:
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--static", nargs="*", default=[], help="input data used as-is")
    parser.add_argument("--generated", nargs="*", default=[], help="generated dataset paths")
    parser.add_argument("--checkpoints", nargs="*", default=[], help="checkpoint globs")
    parser.add_argument("--untracked-only", action="store_true", help="hide files git tracks")
    parser.add_argument("--missing-only", action="store_true", help="hide files present on disk")
    parser.add_argument("--paths", action="store_true",
                        help="print only the paths of untracked files present on disk, one per "
                             "line (the input of `make push-data`)")
    args = parser.parse_args()
    root = args.root.resolve()
    git = tracked_files(root)

    sections: list[tuple[str, list[tuple[str, str]]]] = []  # (title, [(path, note)])
    seen: set[str] = set()

    def add(title, entries):
        fresh = []
        for path, note in entries:
            if path not in seen:
                seen.add(path)
                fresh.append((path, note))
        sections.append((title, fresh))

    add("input data (used as-is)", [(relative(p, root), "") for p in args.static])
    add("generated datasets (rebuild with `make <path>`)",
        [(relative(p, root), "") for p in sorted(set(args.generated))])

    named = []
    for pattern in args.checkpoints:
        pattern = relative(pattern, root)
        hits = sorted(glob.glob(str(root / pattern)))
        named += [(Path(h).relative_to(root).as_posix(), "") for h in hits] or [(pattern, "pattern, no match")]
    add("checkpoints named by the Makefile (neuron pipeline)", named)

    add("checkpoints recorded in result JSONs under experiments/",
        sorted((p, f"<- {j}") for p, j in recorded_checkpoints(root).items()))

    if args.paths:
        for title, entries in sections:
            for path, note in entries:
                if path not in git and size(root / path) is not None and note != "pattern, no match":
                    print(path)
        return

    total = missing = untracked = 0
    present_bytes = 0
    for title, entries in sections:
        shown = []
        for path, note in entries:
            n = None if note == "pattern, no match" else size(root / path)
            in_git = path in git
            if args.untracked_only and in_git:
                continue
            total += 1
            missing += n is None
            untracked += not in_git
            present_bytes += n or 0
            if not (args.missing_only and n is not None):
                shown.append((path, note, n, in_git))
        print(f"== {title}: {len(shown)}")
        for path, note, n, in_git in shown:
            print(f"  {'tracked' if in_git else 'untracked':9} {'present' if n is not None else 'MISSING':7} "
                  f"{human(n):>9}  {path}" + (f"  {note}" if note and n is None else ""))
    print(f"\n{total} files: {total - untracked} tracked, {untracked} not in git; "
          f"{total - missing} present here ({human(present_bytes)}), {missing} missing")


if __name__ == "__main__":
    main()
