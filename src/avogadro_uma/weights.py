#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-uma/

"""Find and download the UMA weights. Must not import torch or fairchem."""

import errno
import os
import shutil
import time

import huggingface_hub
from avogadro.command import report_progress
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

REPO_ID = "facebook/UMA"
MODEL_NAME = "uma-s-1p2p1"
# (subfolder, filename) of everything fairchem needs to load the model
FILES = (
    ("checkpoints", f"{MODEL_NAME}.pt"),
    ("references", "iso_atom_elem_refs.yaml"),
    ("references", "form_elem_refs.yaml"),
)
DOWNLOAD_BYTES = 2.4e9  # free space wanted for the checkpoint
MENU = "Extensions > UMA > Set Up UMA Model…"
MODEL_PAGE = f"https://huggingface.co/{REPO_ID}"
TOKEN_PAGE = "https://huggingface.co/settings/tokens"

NO_TOKEN = (
    "No Hugging Face token found. Request access at "
    f"{MODEL_PAGE} , create a token at {TOKEN_PAGE} , and enter it here."
)
BAD_TOKEN = (
    "Hugging Face did not accept that token. Check that it was copied "
    f"completely and has not been revoked: {TOKEN_PAGE}"
)
NO_ACCESS = (
    "The token is valid, but it cannot read the UMA model yet.\n"
    f"1. Accept the license and request access at {MODEL_PAGE} , then wait "
    "for approval.\n"
    f"2. A fine-grained token ({TOKEN_PAGE}) also needs the permission "
    '"Read access to contents of all public gated repos you can access".'
)
NETWORK = (
    "Could not reach Hugging Face. Check your internet connection (and any "
    "proxy) and try again."
)
DISK_FULL = "Not enough disk space: the UMA model needs about 2.3 GB in {}"


class DownloadError(Exception):
    """A failure with a message meant for the user."""


def cache_dir():
    """The directory fairchem loads weights from."""
    return os.environ.get("FAIRCHEM_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "fairchem"
    )


def missing_files():
    missing = []
    for subfolder, filename in FILES:
        path = huggingface_hub.try_to_load_from_cache(
            REPO_ID, f"{subfolder}/{filename}", cache_dir=cache_dir()
        )
        # None, or a sentinel object, when the file is not there
        if not (isinstance(path, str) and os.path.exists(path)):
            missing.append((subfolder, filename))
    return missing


def is_cached():
    return not missing_files()


def download(token=None, progress=report_progress):
    """Fetch any missing files. A typed token is used here and never saved."""
    missing = missing_files()
    if not missing:
        return

    token = (token or "").strip()
    stage = "token"
    try:
        token = token or huggingface_hub.get_token()
        if not token:
            raise DownloadError(NO_TOKEN)
        if FILES[0] in missing and _free_bytes(cache_dir()) < DOWNLOAD_BYTES:
            raise DownloadError(DISK_FULL.format(cache_dir()))

        progress("Checking access to the UMA model…")
        huggingface_hub.whoami(token=token)
        stage = "access"
        huggingface_hub.auth_check(REPO_ID, token=token)
        for subfolder, filename in missing:
            huggingface_hub.hf_hub_download(
                REPO_ID,
                filename,
                subfolder=subfolder,
                cache_dir=cache_dir(),
                token=token,
                tqdm_class=_progress_bar(progress),
            )
    except DownloadError:
        raise
    except Exception as error:  # noqa: BLE001
        # "from None" keeps the original, and anything in it, out of sight
        raise DownloadError(_explain(error, stage, token)) from None


def _free_bytes(path):
    while not os.path.exists(path) and os.path.dirname(path) != path:
        path = os.path.dirname(path)
    return shutil.disk_usage(path).free


def _explain(error, stage, token):
    # LocalEntryNotFoundError: the server could not be asked about a file
    if isinstance(
        error, (ConnectionError, TimeoutError, LocalEntryNotFoundError)
    ) or type(error).__module__.startswith(("httpx", "requests", "urllib3")):
        return NETWORK
    if isinstance(error, HfHubHTTPError):
        status = getattr(error.response, "status_code", None)
        if stage == "token" and status == 401:
            return BAD_TOKEN
        if stage == "access" and status in (401, 403, 404):
            return NO_ACCESS
        return f"Hugging Face returned an error (HTTP {status}). Try later."
    detail = f"{type(error).__name__}: {error}"
    if getattr(error, "errno", None) == errno.ENOSPC or "No space" in detail:
        return DISK_FULL.format(cache_dir())
    if token:
        detail = detail.replace(token, "***")
    return f"The download failed. {detail}"


def _progress_bar(progress):
    """A tqdm class that also reports the large file to Avogadro, in MB."""
    from tqdm import tqdm

    class ProgressBar(tqdm):
        last_report = 0.0

        def update(self, n=1):
            shown = super().update(n)
            total = self.total or 0
            now = time.monotonic()
            if total > 1e7 and (
                now - self.last_report > 0.5 or self.n >= total
            ):
                self.last_report = now
                done, size = int(self.n / 1e6), int(total / 1e6)
                progress(
                    f"Downloading UMA model ({done} of {size} MB)", done, size
                )
            return shown

        # With these, Xet downloads use one bar instead of two
        def update_transfer(self, n=1):
            pass

        def set_transfer_postfix_str(self, *args, **kwargs):
            pass

    return ProgressBar
