#!/usr/bin/env python3
"""Start a driver from the newest release: the only way a driver runs.

    python3 scripts/run_release.py features configs/443screen2_features.json --plan
    python3 scripts/run_release.py features configs/443screen2_features.json

The files of the clone this script is in are never run. The newest release tag of the clone
(``release-v<N>``, made by ``scripts/make_release.py``) must have its record on the bucket; its
commit is cloned once to ``<copies>/release-v<N>/pyali`` with a record file beside it, and the
driver is started there with the release's own interpreter setting, config files and code. Every
machine then runs the same code, and a later commit cannot change a run that has started.
Arguments after the driver's name go to the driver; a config path is read from the release copy.

Returns:
    The driver's exit status; 1 when no release could be started.
"""
import os
import shutil
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

import releases

DRIVERS = {"features": os.path.join("scripts", "run_features.py")}


class NoRelease(Exception):
    """No release can be started."""


def git(repository, *arguments):
    r = subprocess.run(["git", "-C", repository] + list(arguments), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    if r.returncode != 0:
        raise NoRelease(f"git {' '.join(arguments)}\n{r.stderr.strip()}")
    return r.stdout.strip()


def newest_release(clone):
    """``(release, settings)`` of the newest release tag of ``clone``; the settings are the release's own."""
    tag = releases.newest_tag(git(clone, "tag", "-l", releases.TAG_PREFIX + "*").split())
    if tag is None:
        raise NoRelease(f"no release tag in {clone}; scripts/make_release.py makes one")
    commit = git(clone, "rev-parse", f"{tag}^{{commit}}")
    settings = releases.read_settings(git(clone, "show", f"{tag}:{releases.SETTINGS_FILE}"))
    return releases.Release(tag=tag, commit=commit), settings


def require_record(settings, newest):
    uri = releases.record_uri(settings, newest.tag)
    r = subprocess.run(["aws", "s3", "cp", uri, "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    if r.returncode != 0 or releases.read_record(r.stdout) != newest:
        raise NoRelease(f"{newest.tag} ({newest.commit}) is not recorded at {uri} (scripts/make_release.py records it)")


def release_copy(clone, newest, settings):
    """The repository of the copy of ``newest``, made from ``clone`` when it does not exist."""
    repository = releases.copy_repository(settings, newest.tag)
    held = releases.read_copy_record(repository)
    if held == newest:
        return repository
    folder = os.path.dirname(repository)
    if os.path.exists(folder):
        raise NoRelease(f"{folder} is not a copy of {newest.tag} = {newest.commit}: it holds {held}")
    require_record(settings, newest)
    staging = folder + ".tmp"
    shutil.rmtree(staging, ignore_errors=True)
    staged_repository = os.path.join(staging, releases.COPY_REPOSITORY)
    os.makedirs(staging)
    git(clone, "clone", "-q", "--no-hardlinks", clone, staged_repository)
    git(staged_repository, "checkout", "-q", "--detach", newest.commit)
    with open(releases.copy_record_path(staged_repository), "w") as f:
        f.write(releases.record_text(newest))
    os.rename(staging, folder)
    print(f"[run_release] {newest.tag} ({newest.commit}) copied to {repository}", file=sys.stderr, flush=True)
    return repository


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] not in DRIVERS:
        print(f"usage: run_release.py <{'|'.join(sorted(DRIVERS))}> [driver arguments]", file=sys.stderr)
        return 1
    try:
        newest, settings = newest_release(_REPO)
        repository = release_copy(_REPO, newest, settings)
    except (NoRelease, releases.ReleaseError) as e:
        print(f"[run_release] nothing started: {e}", file=sys.stderr, flush=True)
        return 1
    os.chdir(repository)
    os.execv(settings.python, [settings.python, DRIVERS[arguments[0]]] + arguments[1:])


if __name__ == "__main__":
    sys.exit(main())
