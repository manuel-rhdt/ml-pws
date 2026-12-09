"""Fetch and publish the data files that git does not track.

The repository keeps no model checkpoints and no generated datasets (see "What is not in
the repository" in the README).  They live in an S3-compatible bucket, for example a
public Backblaze B2 bucket, and ``data-manifest.json`` in the repository records what
belongs there:

    {
      "version": 1,
      "remote": "s3://BUCKET/PREFIX",
      "endpoint_url": "https://s3.REGION.backblazeb2.com",
      "files": {"data/mixed_factor/mixed_d20_N5000.h5": {"sha256": "...", "size": 123}}
    }

Every file is verified against its SHA-256 before it is moved into place, so a truncated
or tampered download never ends up where an experiment reads it, and a file that is
already correct is not fetched again.  A published file is never overwritten: new data
goes under a new ``remote`` prefix.

Transport is fsspec, which is what pandas, dask, xarray and zarr use.  ``file://`` and
``memory://`` remotes work as well, which is how the tests run without a network.
Install the extra with ``pip install -e ".[remote]"`` (fsspec and s3fs).

Command line (run from the repository root; the Makefile wraps these):

    python -m ml_pws.data.remote pull   [PATTERN ...] [--force]
    python -m ml_pws.data.remote verify [PATTERN ...]
    python -m ml_pws.data.remote push   PATH ... | -        # needs credentials, see below

Reading from a public bucket needs no credentials.  Publishing reads the usual
``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY``; for Backblaze these are the
application key id and the application key.  The remote and endpoint can be overridden
with ``ML_PWS_DATA_REMOTE`` and ``ML_PWS_DATA_ENDPOINT``, the manifest location with
``ML_PWS_DATA_MANIFEST``.  From Python, ``ensure_local(path)`` fetches one file on
demand; ``ML_PWS_NO_FETCH=1`` turns that into a plain error.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

MANIFEST_NAME = "data-manifest.json"
MANIFEST_VERSION = 1
CHUNK = 8 * 1024 * 1024


class RemoteDataError(RuntimeError):
    """Base class: the message says what to do about it."""


class IntegrityError(RemoteDataError):
    """A downloaded or local file does not match the manifest."""


@dataclass
class Manifest:
    remote: str = ""
    endpoint_url: str = ""
    files: dict[str, dict] = field(default_factory=dict)
    path: Path | None = None

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        data = json.loads(path.read_text())
        if data.get("version") != MANIFEST_VERSION:
            raise RemoteDataError(f"{path}: unsupported manifest version {data.get('version')!r}")
        files = data.get("files", {})
        for rel in files:
            _check_relative(rel)
        return cls(
            remote=os.environ.get("ML_PWS_DATA_REMOTE", data.get("remote", "")),
            endpoint_url=os.environ.get("ML_PWS_DATA_ENDPOINT", data.get("endpoint_url", "")),
            files=files,
            path=path,
        )

    def save(self, path: Path | None = None) -> None:
        path = path or self.path
        body = {"version": MANIFEST_VERSION, "remote": self.remote,
                "endpoint_url": self.endpoint_url, "files": dict(sorted(self.files.items()))}
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(body, indent=1) + "\n")
        os.replace(tmp, path)

    def select(self, patterns: list[str] | None) -> list[str]:
        """Manifest paths matching any glob or directory prefix; all when none given."""
        if not patterns:
            return sorted(self.files)
        chosen = []
        for rel in sorted(self.files):
            if any(fnmatch.fnmatch(rel, p) or rel.startswith(p.rstrip("/") + "/") for p in patterns):
                chosen.append(rel)
        return chosen


def default_manifest_path(root: Path) -> Path:
    return Path(os.environ.get("ML_PWS_DATA_MANIFEST", root / MANIFEST_NAME))


def _check_relative(rel: str) -> None:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise RemoteDataError(f"manifest path {rel!r} must be relative and stay inside the repository")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _filesystem(manifest: Manifest, *, writable: bool):
    """(fsspec filesystem, object-key prefix) for the manifest's remote."""
    try:
        import fsspec
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RemoteDataError('fsspec is not installed: pip install -e ".[remote]"') from exc
    if not manifest.remote:
        raise RemoteDataError(
            "no remote configured: set \"remote\" in data-manifest.json or ML_PWS_DATA_REMOTE "
            "(for example s3://BUCKET/PREFIX)")
    options: dict = {}
    if manifest.remote.split("://", 1)[0] in ("s3", "s3a"):
        options["anon"] = not writable
        if manifest.endpoint_url:
            options["client_kwargs"] = {"endpoint_url": manifest.endpoint_url}
        if writable:
            # Newer botocore adds checksum headers that some S3-compatible stores
            # (Backblaze among them) do not accept; only send them when required.
            os.environ.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required")
            os.environ.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "when_required")
    try:
        fs, prefix = fsspec.core.url_to_fs(manifest.remote, **options)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RemoteDataError(f'{exc}. Install the remote extra: pip install -e ".[remote]"') from exc
    return fs, prefix.rstrip("/")


def local_state(root: Path, rel: str, entry: dict) -> str:
    """'ok', 'missing' or 'corrupt' for one manifest entry on this machine."""
    path = root / rel
    if not path.is_file():
        return "missing"
    if path.stat().st_size != entry["size"] or sha256_file(path) != entry["sha256"]:
        return "corrupt"
    return "ok"


def verify(manifest: Manifest, root: Path, patterns=None, workers: int = 4) -> dict[str, str]:
    """{path: 'ok' | 'missing' | 'corrupt'}.  Offline: only reads local files."""
    rels = manifest.select(patterns)
    with ThreadPoolExecutor(workers) as pool:
        states = pool.map(lambda r: local_state(root, r, manifest.files[r]), rels)
        return dict(zip(rels, states))


def _download(fs, prefix: str, root: Path, rel: str, entry: dict) -> None:
    dest = root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        fs.get_file(f"{prefix}/{rel}", str(part))
        got_size, got_hash = part.stat().st_size, sha256_file(part)
        if got_size != entry["size"] or got_hash != entry["sha256"]:
            raise IntegrityError(
                f"{rel}: downloaded {got_size} bytes, sha256 {got_hash}; the manifest says "
                f"{entry['size']} bytes, sha256 {entry['sha256']}. The remote object is wrong "
                "or the manifest is stale.")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def pull(manifest: Manifest, root: Path, patterns=None, *, force: bool = False,
         workers: int = 4, log=print) -> dict[str, list[str]]:
    """Download what is missing or corrupt; leave correct files alone.

    Returns {"downloaded": [...], "present": [...]}.  Every failure is collected and
    raised together at the end, so one bad object does not hide the others.
    """
    rels = manifest.select(patterns)
    if not manifest.files:
        raise RemoteDataError("the manifest lists no files yet: publish them with `make push-data`")
    if not rels:
        raise RemoteDataError(f"nothing in the manifest matches {patterns}")
    states = {} if force else verify(manifest, root, patterns, workers)
    todo = [r for r in rels if force or states[r] != "ok"]
    present = [r for r in rels if r not in todo]
    if todo:
        fs, prefix = _filesystem(manifest, writable=False)

        def one(rel):
            try:
                _download(fs, prefix, root, rel, manifest.files[rel])
                log(f"fetched  {rel}")
                return None
            except Exception as exc:  # collected below
                return f"{rel}: {exc}"

        with ThreadPoolExecutor(workers) as pool:
            errors = [e for e in pool.map(one, todo) if e]
        if errors:
            raise RemoteDataError(f"{len(errors)} of {len(todo)} downloads failed:\n  " + "\n  ".join(errors))
    return {"downloaded": todo, "present": present}


def push(manifest: Manifest, root: Path, paths: list[str], *, overwrite: bool = False,
         workers: int = 4, log=print) -> dict[str, list[str]]:
    """Upload files and record them in the manifest (which is saved at the end).

    A path already published with different content is refused unless ``overwrite``:
    published data stays immutable, new data goes under a new remote prefix.
    """
    for rel in paths:
        _check_relative(rel)
        if not (root / rel).is_file():
            raise RemoteDataError(f"{rel}: not a file under {root}")
    fs, prefix = _filesystem(manifest, writable=True)

    def one(rel):
        local = root / rel
        entry = {"sha256": sha256_file(local), "size": local.stat().st_size}
        old = manifest.files.get(rel)
        if old == entry and fs.exists(f"{prefix}/{rel}") and fs.info(f"{prefix}/{rel}")["size"] == entry["size"]:
            return rel, entry, "unchanged"
        if old and old != entry and not overwrite:
            raise RemoteDataError(
                f"{rel}: already published with different content. Published data is not "
                "overwritten; change the remote prefix for a new version, or pass --overwrite.")
        if {fs.protocol} & {"file", "local"} if isinstance(fs.protocol, str) else set(fs.protocol) & {"file", "local"}:
            fs.makedirs(fs._parent(f"{prefix}/{rel}"), exist_ok=True)  # object stores have no directories
        fs.put_file(str(local), f"{prefix}/{rel}")
        if fs.info(f"{prefix}/{rel}")["size"] != entry["size"]:
            raise IntegrityError(f"{rel}: the remote object has the wrong size after upload")
        return rel, entry, "uploaded"

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, paths))
    out: dict[str, list[str]] = {"uploaded": [], "unchanged": []}
    for rel, entry, status in results:
        manifest.files[rel] = entry
        out[status].append(rel)
        log(f"{status:9}{rel}")
    manifest.save()
    return out


def ensure_local(path: str | os.PathLike, root: Path | None = None) -> Path:
    """Return ``path``, fetching it from the remote first if it is missing.

    For scripts that read a data file or checkpoint: call this on the path before
    opening it.  ``ML_PWS_NO_FETCH=1`` disables the download.
    """
    root = Path(root) if root else Path.cwd()
    p = Path(path)
    target = p if p.is_absolute() else root / p
    if target.is_file():
        return target
    rel = target.relative_to(root).as_posix() if target.is_relative_to(root) else None
    hint = "run `make pull-data` to fetch it, or `make data-deps` to see what is needed"
    manifest_path = default_manifest_path(root)
    if os.environ.get("ML_PWS_NO_FETCH") or rel is None or not manifest_path.is_file():
        raise FileNotFoundError(f"{path}: {hint}")
    manifest = Manifest.load(manifest_path)
    if rel not in manifest.files:
        raise FileNotFoundError(f"{path} is not in {manifest_path.name}: {hint}")
    pull(manifest, root, [rel], log=lambda *_: None)
    return target


def _cli(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root (default: cwd)")
    parser.add_argument("--manifest", type=Path, help=f"default: ROOT/{MANIFEST_NAME}")
    parser.add_argument("--workers", type=int, default=4)
    sub = parser.add_subparsers(dest="command", required=True)
    p_pull = sub.add_parser("pull", help="download missing or corrupt files")
    p_pull.add_argument("patterns", nargs="*", help="globs or directory prefixes; default all")
    p_pull.add_argument("--force", action="store_true", help="download even if the file is correct")
    p_ver = sub.add_parser("verify", help="check local files against the manifest (offline)")
    p_ver.add_argument("patterns", nargs="*")
    p_push = sub.add_parser("push", help="upload files and update the manifest")
    p_push.add_argument("paths", nargs="+", help="repo-relative paths, or - to read them from stdin")
    p_push.add_argument("--overwrite", action="store_true", help="replace a published file")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    manifest_path = args.manifest or default_manifest_path(root)
    try:
        if args.command == "push" and not manifest_path.is_file():
            manifest = Manifest(path=manifest_path,
                                remote=os.environ.get("ML_PWS_DATA_REMOTE", ""),
                                endpoint_url=os.environ.get("ML_PWS_DATA_ENDPOINT", ""))
        else:
            manifest = Manifest.load(manifest_path)
        if args.command == "pull":
            res = pull(manifest, root, args.patterns, force=args.force, workers=args.workers)
            print(f"{len(res['downloaded'])} fetched, {len(res['present'])} already correct")
        elif args.command == "verify":
            states = verify(manifest, root, args.patterns, args.workers)
            for rel, state in states.items():
                if state != "ok":
                    print(f"{state:8} {rel}")
            counts = {s: list(states.values()).count(s) for s in ("ok", "missing", "corrupt")}
            print(f"{counts['ok']} ok, {counts['missing']} missing, {counts['corrupt']} corrupt")
            return 1 if counts["corrupt"] or counts["missing"] else 0
        else:
            paths = [ln.strip() for ln in sys.stdin if ln.strip()] if args.paths == ["-"] else args.paths
            if not paths:
                raise RemoteDataError("no paths to push")
            res = push(manifest, root, paths, overwrite=args.overwrite, workers=args.workers)
            print(f"{len(res['uploaded'])} uploaded, {len(res['unchanged'])} unchanged; "
                  f"manifest written to {manifest_path}")
    except RemoteDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
