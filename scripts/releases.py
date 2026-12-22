"""Releases: the tagged commits that drivers run from.

A release is a commit that passed the release gate (``scripts/make_release.py``): it carries the tag
``release-v<N>``, the tag is on every remote, and a record of it is on the bucket. A driver runs
from a copy of a release (``scripts/run_release.py``), never from a working clone: the copy is a
clone checked out at the release's commit, with a record file beside it that names the release.

Everything here is pure or reads one local file, and needs the standard library only, so the
two scripts run with any Python 3; git and S3 are used by the scripts.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

TAG_PREFIX = "release-v"
SETTINGS_FILE = "configs/release.json"
COPY_RECORD = "release.json"
COPY_REPOSITORY = "pyali"
_TAG = re.compile(re.escape(TAG_PREFIX) + r"(?P<number>[1-9]\d*)$")


class ReleaseError(ValueError):
    """Release settings or a release record that cannot be used."""


@dataclass(frozen=True)
class ReleaseSettings:
    """Where releases are recorded and copied to (:data:`SETTINGS_FILE`).

    Attributes:
        records: ``s3://`` prefix that holds one record per release.
        copies: absolute local directory that holds one copy per release.
        python: absolute path of the interpreter that runs the release gate and the drivers.
    """
    records: str
    copies: str
    python: str


@dataclass(frozen=True)
class Release:
    """A release.

    Attributes:
        tag: the release's tag, ``release-v<N>``.
        commit: full hash of the commit the tag names.
    """
    tag: str
    commit: str


def tag_number(tag: str) -> Optional[int]:
    """``N`` of ``release-v<N>``; ``None`` for any other tag."""
    match = _TAG.match(tag)
    return int(match.group("number")) if match else None


def newest_tag(tags: Iterable[str]) -> Optional[str]:
    """The release tag with the highest number among ``tags``; ``None`` when there is none."""
    numbers = [n for n in map(tag_number, tags) if n is not None]
    return f"{TAG_PREFIX}{max(numbers)}" if numbers else None


def next_tag(tags: Iterable[str]) -> str:
    """The tag of the release after the newest one among ``tags``."""
    newest = newest_tag(tags)
    return f"{TAG_PREFIX}{(tag_number(newest) if newest else 0) + 1}"


def read_settings(text: str) -> ReleaseSettings:
    """The release settings in the JSON ``text``.

    Raises:
        ReleaseError: on an unknown key, a missing key, a value that is not a string, a
            ``records`` that is not an ``s3://`` prefix or a local path that is not absolute.
    """
    data = json.loads(text)
    names = set(ReleaseSettings.__dataclass_fields__)
    if not isinstance(data, dict) or set(data) != names or not all(isinstance(v, str) for v in data.values()):
        raise ReleaseError(f"{SETTINGS_FILE} must hold exactly the string keys {sorted(names)}")
    settings = ReleaseSettings(**data)
    if not settings.records.startswith("s3://") or settings.records.endswith("/"):
        raise ReleaseError(f"records must be an s3:// prefix without a trailing slash, got {settings.records!r}")
    for name in ("copies", "python"):
        if not os.path.isabs(getattr(settings, name)):
            raise ReleaseError(f"{name} must be an absolute path, got {getattr(settings, name)!r}")
    return settings


def record_uri(settings: ReleaseSettings, tag: str) -> str:
    """``s3://`` URI of the record of release ``tag``."""
    return f"{settings.records}/{tag}.json"


def record_bucket_and_key(uri: str) -> Tuple[str, str]:
    """``(bucket, key)`` of the ``s3://`` URI of a record."""
    bucket, _, key = uri[len("s3://"):].partition("/")
    return bucket, key


def copy_repository(settings: ReleaseSettings, tag: str) -> str:
    """Local directory of the repository of the copy of release ``tag``."""
    return os.path.join(settings.copies, tag, COPY_REPOSITORY)


def copy_record_path(repository: str) -> str:
    """Path of the record file beside a release copy's ``repository``."""
    return os.path.join(os.path.dirname(os.path.abspath(repository)), COPY_RECORD)


def record_text(release: Release, **details: str) -> str:
    """A release record as JSON text: the release and ``details``."""
    return json.dumps(dict(details, tag=release.tag, commit=release.commit), indent=1, sort_keys=True) + "\n"


def read_record(text: str) -> Release:
    """The release a record names.

    Raises:
        ReleaseError: when the text is not a record of a release.
    """
    try:
        data = json.loads(text)
        release = Release(tag=data["tag"], commit=data["commit"])
    except (ValueError, KeyError, TypeError):
        raise ReleaseError("not a release record") from None
    if not (isinstance(release.tag, str) and isinstance(release.commit, str)
            and tag_number(release.tag) is not None and re.fullmatch(r"[0-9a-f]{40}", release.commit)):
        raise ReleaseError(f"not a release record: tag {release.tag!r}, commit {release.commit!r}")
    return release


def read_copy_record(repository: str) -> Optional[Release]:
    """The release that ``repository`` is a copy of; ``None`` when it is not a release copy."""
    path = copy_record_path(repository)
    if not os.path.isfile(path) or os.path.basename(os.path.abspath(repository)) != COPY_REPOSITORY:
        return None
    with open(path) as f:
        try:
            return read_record(f.read())
        except ReleaseError:
            return None
