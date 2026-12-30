#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-uma/

"""Entry point for the avogadro-uma plugin.

Avogadro calls this as:
    avogadro-uma <identifier> --protocol binary-v1 [--lang <locale>] [--debug]

for an energy model, with the molecule bootstrap JSON on stdin as one compact
line followed by binary coordinate frames, and as `avogadro-uma download` for
the menu command.
"""

import argparse
import os

from . import _stdio


def setup():
    """Download the weights if a Hugging Face login already exists.

    Avogadro runs this once after installing the plugin and shows the output.
    A missing token or approval is expected, so this never fails.
    """
    # Ignore an offline setting: setup is here to download.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    menu = "Extensions > UMA > Set Up UMA Model..."
    try:
        from . import weights

        if weights.is_cached():
            print("The UMA model is already downloaded.")
            return
        print("Looking for a Hugging Face login...", flush=True)
        weights.download()
        print("The UMA model has been downloaded.")
    except Exception as error:  # noqa: BLE001
        message = f"{error}\nTo finish setting up, use {menu}"
        # The output may be a console that cannot encode every character.
        message = message.encode("ascii", "replace").decode("ascii")
        print(f"The UMA model was not downloaded.\n{message}")


def main():
    parser = argparse.ArgumentParser("avogadro-uma")
    # Avogadro always passes the feature identifier as the first argument.
    parser.add_argument("feature")
    # Every plugin must accept these without crashing, even if it ignores them.
    parser.add_argument("--lang", nargs="?", default="en")
    parser.add_argument("--debug", action="store_true")
    # Sent for any energy model declaring protocol = "binary-v1".
    parser.add_argument("--protocol", nargs="?", default="binary-v1")
    args = parser.parse_args()

    # Imports are delayed so each feature loads only what it needs.
    if args.feature == "download":
        from .download import run

        run()
        return

    # Claim the protocol stream before importing anything that may print.
    protocol_out = _stdio.claim_stdout()
    from ._uma_server import MODELS, run

    if args.feature not in MODELS:
        parser.error(f"unknown feature: {args.feature}")
    run(args.feature, protocol_out)
