"""The shared copy of the non-git files: publish, fetch, verify.

What the module promises, and what these tests pin:

  * a file is moved into place only after its sha256 and size match the manifest, and a
    failed download leaves nothing behind (no partial file where an experiment reads it);
  * correct files are not downloaded again;
  * published data is never silently overwritten;
  * manifest paths cannot escape the repository.

Most tests use a `file://` remote, which runs the same fsspec code path without a
network.  `test_s3_roundtrip` drives the real `s3://` path with `anon=True` and an
endpoint URL against a local moto server; it is skipped when moto or s3fs is missing.
"""

import json
import os
from pathlib import Path

import pytest

fsspec = pytest.importorskip("fsspec")

from ml_pws.data import remote  # noqa: E402  (after the importorskip)

PAYLOAD = {
    "data/a/one.h5": b"first" * 1000,
    "experiments/run/checkpoints/best.ckpt": b"weights" * 4000,
}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for rel, blob in PAYLOAD.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(blob)
    return root


@pytest.fixture
def bucket(tmp_path):
    return tmp_path / "bucket"


def new_manifest(root, bucket):
    return remote.Manifest(remote=f"file://{bucket}/v1", path=root / remote.MANIFEST_NAME)


def published(repo, bucket):
    """A manifest with PAYLOAD published to the file:// bucket."""
    m = new_manifest(repo, bucket)
    remote.push(m, repo, list(PAYLOAD), log=lambda *_: None)
    return remote.Manifest.load(repo / remote.MANIFEST_NAME)


def wipe(repo):
    for rel in PAYLOAD:
        (repo / rel).unlink()


def test_roundtrip_restores_identical_bytes(repo, bucket):
    m = published(repo, bucket)
    wipe(repo)
    res = remote.pull(m, repo, log=lambda *_: None)
    assert sorted(res["downloaded"]) == sorted(PAYLOAD)
    for rel, blob in PAYLOAD.items():
        assert (repo / rel).read_bytes() == blob
    assert not list(repo.rglob("*.part"))


def test_manifest_records_hash_and_size_and_is_sorted(repo, bucket):
    published(repo, bucket)
    body = json.loads((repo / remote.MANIFEST_NAME).read_text())
    assert list(body["files"]) == sorted(PAYLOAD)
    entry = body["files"]["data/a/one.h5"]
    assert entry["size"] == len(PAYLOAD["data/a/one.h5"])
    assert entry["sha256"] == remote.sha256_file(repo / "data/a/one.h5")


def test_correct_files_are_not_downloaded_again(repo, bucket, monkeypatch):
    m = published(repo, bucket)
    calls = []
    real = remote._download
    monkeypatch.setattr(remote, "_download", lambda *a, **k: (calls.append(a[3]), real(*a, **k)))
    res = remote.pull(m, repo, log=lambda *_: None)
    assert calls == [] and sorted(res["present"]) == sorted(PAYLOAD)
    remote.pull(m, repo, force=True, log=lambda *_: None)
    assert sorted(calls) == sorted(PAYLOAD)


def test_corrupt_local_file_is_replaced(repo, bucket):
    m = published(repo, bucket)
    (repo / "data/a/one.h5").write_bytes(b"truncated")
    assert remote.verify(m, repo)["data/a/one.h5"] == "corrupt"
    remote.pull(m, repo, log=lambda *_: None)
    assert (repo / "data/a/one.h5").read_bytes() == PAYLOAD["data/a/one.h5"]


def test_bad_remote_object_is_rejected_and_leaves_nothing(repo, bucket):
    m = published(repo, bucket)
    wipe(repo)
    (bucket / "v1" / "data/a/one.h5").write_bytes(b"tampered")
    with pytest.raises(remote.RemoteDataError, match="data/a/one.h5.*sha256"):
        remote.pull(m, repo, log=lambda *_: None)
    assert not (repo / "data/a/one.h5").exists()
    assert not list(repo.rglob("*.part"))
    # the other file was still fetched: failures are collected, not fatal to the rest
    assert (repo / "experiments/run/checkpoints/best.ckpt").read_bytes() == PAYLOAD["experiments/run/checkpoints/best.ckpt"]


def test_pull_selects_by_prefix_and_glob(repo, bucket):
    m = published(repo, bucket)
    wipe(repo)
    remote.pull(m, repo, ["experiments"], log=lambda *_: None)
    assert (repo / "experiments/run/checkpoints/best.ckpt").exists()
    assert not (repo / "data/a/one.h5").exists()
    remote.pull(m, repo, ["data/*/*.h5"], log=lambda *_: None)
    assert (repo / "data/a/one.h5").exists()
    with pytest.raises(remote.RemoteDataError, match="nothing in the manifest"):
        remote.pull(m, repo, ["nope/*"], log=lambda *_: None)


def test_published_files_are_not_overwritten(repo, bucket):
    m = published(repo, bucket)
    (repo / "data/a/one.h5").write_bytes(b"new content")
    with pytest.raises(remote.RemoteDataError, match="already published"):
        remote.push(m, repo, ["data/a/one.h5"], log=lambda *_: None)
    remote.push(m, repo, ["data/a/one.h5"], overwrite=True, log=lambda *_: None)
    assert m.files["data/a/one.h5"]["size"] == len(b"new content")


def test_push_is_idempotent(repo, bucket):
    m = published(repo, bucket)
    res = remote.push(m, repo, list(PAYLOAD), log=lambda *_: None)
    assert res["uploaded"] == [] and sorted(res["unchanged"]) == sorted(PAYLOAD)


def test_push_rejects_missing_file_and_escaping_paths(repo, bucket):
    m = new_manifest(repo, bucket)
    with pytest.raises(remote.RemoteDataError, match="not a file"):
        remote.push(m, repo, ["data/missing.h5"], log=lambda *_: None)
    for bad in ("../outside", "/abs/path", "a/../../b"):
        with pytest.raises(remote.RemoteDataError, match="relative"):
            remote.push(m, repo, [bad], log=lambda *_: None)


def test_manifest_with_escaping_path_is_refused(repo):
    path = repo / remote.MANIFEST_NAME
    path.write_text(json.dumps({"version": 1, "remote": "", "files": {"../x": {"sha256": "0", "size": 1}}}))
    with pytest.raises(remote.RemoteDataError, match="relative"):
        remote.Manifest.load(path)


def test_no_remote_configured_is_a_clear_error(repo):
    m = remote.Manifest(files={"data/a/one.h5": {"sha256": "0" * 64, "size": 1}}, path=repo / remote.MANIFEST_NAME)
    with pytest.raises(remote.RemoteDataError, match="no remote configured"):
        remote.pull(m, repo, log=lambda *_: None)


def test_verify_cli_exit_status(repo, bucket, capsys):
    published(repo, bucket)
    assert remote._cli(["--root", str(repo), "verify"]) == 0
    (repo / "data/a/one.h5").unlink()
    assert remote._cli(["--root", str(repo), "verify"]) == 1
    assert "missing  data/a/one.h5" in capsys.readouterr().out


def test_ensure_local(repo, bucket, monkeypatch):
    published(repo, bucket)
    target = repo / "data/a/one.h5"
    target.unlink()
    monkeypatch.setenv("ML_PWS_NO_FETCH", "1")
    with pytest.raises(FileNotFoundError, match="make pull-data"):
        remote.ensure_local("data/a/one.h5", repo)
    monkeypatch.delenv("ML_PWS_NO_FETCH")
    assert remote.ensure_local("data/a/one.h5", repo) == target
    assert target.read_bytes() == PAYLOAD["data/a/one.h5"]
    with pytest.raises(FileNotFoundError, match="not in"):
        remote.ensure_local("data/unlisted.h5", repo)


def test_s3_roundtrip(repo, tmp_path, monkeypatch):
    """Anonymous read from a public bucket behind a custom endpoint, as for Backblaze."""
    pytest.importorskip("s3fs")
    boto3 = pytest.importorskip("boto3")
    server_mod = pytest.importorskip("moto.server")
    server = server_mod.ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    try:
        host, port = server.get_host_and_port()
        endpoint = f"http://{host}:{port}"
        for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
            monkeypatch.setenv(k, "testing")
        client = boto3.client("s3", endpoint_url=endpoint, region_name="us-east-1")
        client.create_bucket(Bucket="data")
        # a public bucket: anyone may read objects, only the key holder may write
        client.put_bucket_policy(Bucket="data", Policy=json.dumps({
            "Version": "2012-10-17",
            "Statement": [{"Effect": "Allow", "Principal": "*", "Action": "s3:GetObject",
                           "Resource": "arn:aws:s3:::data/*"}]}))
        m = remote.Manifest(remote="s3://data/ml-pws/v1", endpoint_url=endpoint,
                            path=repo / remote.MANIFEST_NAME)
        remote.push(m, repo, list(PAYLOAD), log=lambda *_: None)
        # reading must not need credentials
        for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
            monkeypatch.delenv(k)
        wipe(repo)
        loaded = remote.Manifest.load(repo / remote.MANIFEST_NAME)
        remote.pull(loaded, repo, log=lambda *_: None)
        for rel, blob in PAYLOAD.items():
            assert (repo / rel).read_bytes() == blob
    finally:
        server.stop()


def test_push_input_lists_only_present_untracked_files(tmp_path):
    """`make push-data` pipes `data_deps.py --paths` into `push -`: pin that interface."""
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    work = tmp_path / "work"
    work.mkdir()
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    (work / "data").mkdir()
    (work / "data/made.h5").write_bytes(b"x")          # untracked, present: listed
    (work / "data/tracked.dat").write_bytes(b"y")       # tracked: not listed
    subprocess.run(["git", "-C", str(work), "add", "data/tracked.dat"], check=True)
    out = subprocess.run(
        [sys.executable, str(repo_root / "scripts/dev/data_deps.py"), "--root", str(work),
         "--static", "data/tracked.dat", "--generated", "data/made.h5", "data/not_built.h5",
         "--untracked-only", "--paths"],
        check=True, capture_output=True, text=True).stdout
    assert out.split() == ["data/made.h5"]
