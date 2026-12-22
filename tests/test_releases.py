"""scripts/releases.py and scripts/run_release.py: tags, settings, records and the release copy."""
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import releases as release
import run_release
from releases import Release, ReleaseError, ReleaseSettings

COMMIT = "0123456789abcdef0123456789abcdef01234567"
SETTINGS = ReleaseSettings(records="s3://bucket/AB/pyali/releases", copies="/scratch/pyali_release", python="/venv/bin/python")


def test_release_tags_are_numbered_and_other_tags_are_ignored():
    tags = ["corpus-run-20260829", "release-v2", "release-v10", "release-v1", "release-v03", "release-v4-rc", "xrelease-v99"]
    assert release.newest_tag(tags) == "release-v10" and release.next_tag(tags) == "release-v11"
    assert release.newest_tag(["corpus-run-20260829"]) is None and release.next_tag([]) == "release-v1"
    assert release.tag_number("release-v7") == 7 and release.tag_number("release-v0") is None


def test_committed_settings_load_and_settings_are_closed():
    with open(os.path.join(REPO, release.SETTINGS_FILE)) as f:
        settings = release.read_settings(f.read())
    assert settings.records.startswith("s3://") and os.path.isabs(settings.copies) and os.path.isabs(settings.python)
    good = dict(records=SETTINGS.records, copies=SETTINGS.copies, python=SETTINGS.python)
    assert release.read_settings(json.dumps(good)) == SETTINGS
    for bad in (dict(good, extra="x"), {k: v for k, v in good.items() if k != "python"}, dict(good, copies=3),
                dict(good, records="/local/releases"), dict(good, records=good["records"] + "/"),
                dict(good, copies="relative/dir"), dict(good, python="python")):
        with pytest.raises(ReleaseError):
            release.read_settings(json.dumps(bad))


def test_paths_of_a_release_are_built_from_the_settings_and_the_tag():
    assert release.record_uri(SETTINGS, "release-v7") == "s3://bucket/AB/pyali/releases/release-v7.json"
    assert release.copy_repository(SETTINGS, "release-v7") == "/scratch/pyali_release/release-v7/pyali"
    assert release.copy_record_path("/scratch/pyali_release/release-v7/pyali") == "/scratch/pyali_release/release-v7/release.json"
    assert release.record_bucket_and_key("s3://bucket/AB/pyali/releases/release-v7.json") == ("bucket", "AB/pyali/releases/release-v7.json")


def test_a_record_round_trips_and_anything_else_is_refused():
    made = Release("release-v7", COMMIT)
    text = release.record_text(made, message="m", branch="b", released_utc="2026-12-22T00:00:00Z")
    assert release.read_record(text) == made and json.loads(text)["message"] == "m"
    for bad in ("", "[]", "{}", json.dumps(dict(tag="release-v7", commit="abc")),
                json.dumps(dict(tag="v7", commit=COMMIT)), json.dumps(dict(tag=7, commit=COMMIT))):
        with pytest.raises(ReleaseError):
            release.read_record(bad)


def test_a_working_clone_is_not_a_release_copy(tmp_path):
    assert release.read_copy_record(REPO) is None
    copy = tmp_path / "release-v7" / "pyali"
    copy.mkdir(parents=True)
    assert release.read_copy_record(str(copy)) is None
    (tmp_path / "release-v7" / "release.json").write_text(release.record_text(Release("release-v7", COMMIT)))
    assert release.read_copy_record(str(copy)) == Release("release-v7", COMMIT)
    renamed = tmp_path / "release-v7" / "clone"
    renamed.mkdir()
    assert release.read_copy_record(str(renamed)) is None
    (tmp_path / "release-v7" / "release.json").write_text("not json")
    assert release.read_copy_record(str(copy)) is None


def _git(repository, *arguments):
    subprocess.run(["git", "-C", str(repository), "-c", "user.name=t", "-c", "user.email=t@t"] + list(arguments),
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _clone_with_release(tmp_path, tags=("release-v1",)):
    clone = tmp_path / "clone"
    (clone / "configs").mkdir(parents=True)
    settings = dict(records="s3://bucket/releases", copies=str(tmp_path / "copies"), python=sys.executable)
    (clone / "configs" / "release.json").write_text(json.dumps(settings))
    _git(clone, "init", "-q")
    _git(clone, "add", "-A")
    _git(clone, "commit", "-q", "-m", "first")
    for tag in tags:
        _git(clone, "tag", tag)
    (clone / "later.txt").write_text("a change made after the release\n")
    _git(clone, "add", "-A")
    _git(clone, "commit", "-q", "-m", "later")
    return str(clone)


def test_the_release_copy_is_the_tagged_commit_and_is_made_once(tmp_path, monkeypatch):
    clone = _clone_with_release(tmp_path, tags=("release-v1", "release-v2"))
    newest, settings = run_release.newest_release(clone)
    assert newest.tag == "release-v2" and settings.copies == str(tmp_path / "copies")
    checked = []
    monkeypatch.setattr(run_release, "require_record", lambda settings, newest: checked.append(newest.tag))
    repository = run_release.release_copy(clone, newest, settings)
    assert repository == str(tmp_path / "copies" / "release-v2" / "pyali") and checked == ["release-v2"]
    assert release.read_copy_record(repository) == newest
    assert run_release.git(repository, "rev-parse", "HEAD") == newest.commit
    assert run_release.git(repository, "status", "--porcelain") == "" and not os.path.exists(os.path.join(repository, "later.txt"))
    assert run_release.release_copy(clone, newest, settings) == repository and checked == ["release-v2"]


def test_no_copy_is_made_without_a_record_or_over_another_release(tmp_path, monkeypatch):
    clone = _clone_with_release(tmp_path)
    newest, settings = run_release.newest_release(clone)

    def no_record(settings, newest):
        raise run_release.NoRelease("not recorded")
    monkeypatch.setattr(run_release, "require_record", no_record)
    with pytest.raises(run_release.NoRelease):
        run_release.release_copy(clone, newest, settings)
    assert not os.path.exists(tmp_path / "copies" / "release-v1")
    other = tmp_path / "copies" / "release-v1"
    (other / "pyali").mkdir(parents=True)
    (other / "release.json").write_text(release.record_text(Release("release-v1", COMMIT)))
    monkeypatch.setattr(run_release, "require_record", lambda settings, newest: None)
    with pytest.raises(run_release.NoRelease):
        run_release.release_copy(clone, newest, settings)


def test_a_clone_without_a_release_tag_starts_nothing(tmp_path, capsys):
    clone = _clone_with_release(tmp_path, tags=())
    with pytest.raises(run_release.NoRelease):
        run_release.newest_release(clone)
    assert run_release.main(["extraction"]) == 1 and run_release.main([]) == 1
    assert "usage: run_release.py <features>" in capsys.readouterr().err
