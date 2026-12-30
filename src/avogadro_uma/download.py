#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-uma/

"""The "Set Up UMA Model" menu command: one JSON object in, one out."""

import contextlib
import io
import json
import os
import sys

from . import _stdio

TOKEN_OPTION = "Hugging Face token"


def run():
    # Progress and the result go to the real stdout; anything a library
    # prints goes to stderr.
    out = io.TextIOWrapper(_stdio.claim_stdout(), encoding="utf-8")
    # The user asked to download, so ignore an offline setting.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    try:
        result = _download(out)
    except Exception as error:  # noqa: BLE001
        # Only the type: the text could quote the input, token included.
        result = {"error": f"Set up failed ({type(error).__name__})."}
    out.write(json.dumps(result) + "\n")
    out.flush()


def _download(out):
    raw = sys.stdin.buffer.read().decode("utf-8")
    options = json.loads(raw or "{}").get("options", {})

    from . import weights

    if weights.is_cached():
        return {"message": "The UMA model is already downloaded and ready."}

    def progress(*args):
        with contextlib.redirect_stdout(out):
            weights.report_progress(*args)

    try:
        weights.download(options.get(TOKEN_OPTION), progress)
    except weights.DownloadError as error:
        return {"error": str(error)}
    return {"message": "The UMA model has been downloaded and is ready."}
