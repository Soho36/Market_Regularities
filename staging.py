"""Publish local artifacts on the destination volume with normal inherited permissions."""

import shutil
from contextlib import contextmanager
from uuid import uuid4


@contextmanager
def staging_directory(parent):
    # TemporaryDirectory uses 0700, which can survive a Windows rename and lock
    # the desktop user out of files created by a sandbox account.
    stage = parent / (".stage-" + uuid4().hex)
    stage.mkdir()
    try:
        yield stage
    finally:
        # A successful directory rename already removed this name.
        if stage.exists():
            shutil.rmtree(stage)
