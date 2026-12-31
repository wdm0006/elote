"""Tests for the default dataset cache directory."""

import os
import stat
import tempfile

import pytest

from elote.datasets.base import default_cache_dir

pytestmark = pytest.mark.skipif(not hasattr(os, "getuid"), reason="needs POSIX file ownership")


@pytest.fixture
def shared_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def private_root(shared_tmp):
    return shared_tmp / f"elote_datasets_{os.getuid()}"


def test_default_cache_dir_is_private_to_the_user(shared_tmp, private_root):
    old_umask = os.umask(0)
    try:
        path = default_cache_dir("chess")
        assert default_cache_dir("chess") == path
    finally:
        os.umask(old_umask)

    assert path == str(private_root / "chess")
    assert stat.S_IMODE(private_root.stat().st_mode) == 0o700


def test_default_cache_dir_rejects_a_directory_others_can_write(private_root):
    private_root.mkdir()
    private_root.chmod(0o777)
    with pytest.raises(RuntimeError, match="not private"):
        default_cache_dir("chess")


def test_default_cache_dir_rejects_a_symlink(shared_tmp, private_root):
    (shared_tmp / "elsewhere").mkdir()
    private_root.symlink_to(shared_tmp / "elsewhere")
    with pytest.raises(RuntimeError, match="not private"):
        default_cache_dir("chess")


def test_default_cache_dir_rejects_another_owner(private_root, monkeypatch):
    private_root.mkdir(mode=0o700)
    owner = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: owner + 1)
    private_root.rename(private_root.with_name(f"elote_datasets_{owner + 1}"))
    with pytest.raises(RuntimeError, match="not private"):
        default_cache_dir("chess")


@pytest.mark.parametrize(
    ("module", "name", "folder"),
    [("chess", "ChessDataset", "chess"), ("football", "CollegeFootballDataset", "college_football")],
)
def test_datasets_ignore_files_planted_in_the_shared_directory(shared_tmp, private_root, module, name, folder):
    planted = shared_tmp / "elote_datasets" / folder
    planted.mkdir(parents=True)
    dataset_module = pytest.importorskip(f"elote.datasets.{module}", exc_type=ImportError)

    dataset = getattr(dataset_module, name)()

    assert dataset.cache_dir == str(private_root / folder)
    assert os.path.isdir(dataset.cache_dir)
