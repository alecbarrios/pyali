#!/usr/bin/env python3
"""Make a release: the gate a commit passes before any driver can run it.

    python3 scripts/make_release.py "what this release changes"

Run in a clone, on a branch, with nothing uncommitted. In order:

1. the release gate: the test suite and the check of the generated architecture docs, run with
   the interpreter of ``configs/release.json``;
2. the commit gets the next tag ``release-v<N>``;
3. the branch and the tag are pushed to every remote of the clone, and the tag is read back;
4. the release is recorded at ``<records>/release-v<N>.json`` on the bucket.

``scripts/run_release.py`` runs only a release that has its record. Running this script again on
a commit that already has a release tag finishes steps 3 and 4 for that tag and makes no new one.

Returns:
    Exit status 0 when the release is on every remote and recorded, 1 otherwise.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

import releases

GATE = (("tests", ["-m", "pytest", "-q", "-p", "no:cacheprovider"]),
        ("generated architecture docs", [os.path.join("scripts", "arch_graph.py"), "--check"]))


class ReleaseFailed(Exception):
    """A step of the release did not pass."""


def git(*arguments):
    r = subprocess.run(["git", "-C", _REPO] + list(arguments), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    if r.returncode != 0:
        raise ReleaseFailed(f"git {' '.join(arguments)}\n{r.stderr.strip()}")
    return r.stdout.strip()


def run_gate(python):
    for name, arguments in GATE:
        print(f"[release] gate: {name}", flush=True)
        if subprocess.run([python] + arguments, cwd=_REPO).returncode != 0:
            raise ReleaseFailed(f"the gate did not pass: {name}")


def push_and_read_back(remote, branch, made):
    git("push", "-q", remote, branch)
    git("push", "-q", remote, made.tag)
    on_remote = git("ls-remote", remote, f"refs/tags/{made.tag}").split()
    if not on_remote or on_remote[0] != made.commit:
        raise ReleaseFailed(f"{made.tag} on {remote} is {on_remote[:1] or 'missing'}, expected {made.commit}")


def recorded_release(uri):
    """The release recorded at ``uri``; ``None`` when there is no record."""
    r = subprocess.run(["aws", "s3", "cp", uri, "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    return releases.read_record(r.stdout) if r.returncode == 0 else None


def record_on_bucket(uri, made, message, branch):
    """Writes the release's record unless one is there; an existing record must name the same commit."""
    bucket, key = releases.record_bucket_and_key(uri)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        f.write(releases.record_text(made, message=message, branch=branch,
                                     released_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    try:
        subprocess.run(["aws", "s3api", "put-object", "--bucket", bucket, "--key", key, "--body", f.name,
                        "--if-none-match", "*", "--content-type", "application/json"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        os.remove(f.name)
    if recorded_release(uri) != made:
        raise ReleaseFailed(f"{uri} does not record {made.tag} = {made.commit}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("message", help="what this release changes")
    a = ap.parse_args(argv)
    try:
        if git("status", "--porcelain"):
            raise ReleaseFailed("uncommitted changes: commit first")
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        if branch == "HEAD":
            raise ReleaseFailed("not on a branch")
        with open(os.path.join(_REPO, releases.SETTINGS_FILE)) as f:
            settings = releases.read_settings(f.read())
        remotes = git("remote").split()
        for remote in remotes:
            git("fetch", "-q", "--tags", remote)
        commit = git("rev-parse", "HEAD")
        tag = releases.newest_tag(git("tag", "--points-at", "HEAD").split())
        if tag is None:
            run_gate(settings.python)
            tag = releases.next_tag(git("tag", "-l", releases.TAG_PREFIX + "*").split())
            git("tag", tag)
        made = releases.Release(tag=tag, commit=commit)
        for remote in remotes:
            push_and_read_back(remote, branch, made)
        uri = releases.record_uri(settings, tag)
        record_on_bucket(uri, made, a.message, branch)
    except (ReleaseFailed, releases.ReleaseError) as e:
        print(f"[release] FAILED: {e}", flush=True)
        return 1
    print(f"[release] {tag} = {commit}, on {', '.join(remotes)}, recorded at {uri}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
