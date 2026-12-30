#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-uma/

"""Entry point for the avogadro-uma plugin.

Avogadro calls this as:
    avogadro-uma <identifier> --protocol binary-v1 [--lang <locale>] [--debug]

with the molecule bootstrap JSON on stdin as one compact line, followed by
binary coordinate frames for as long as the model stays loaded.
"""

import argparse

from . import _stdio


def setup():
    """Prepare the model so the first energy evaluation is not the slow one.

    Avogadro runs this once after installing the plugin, with the output shown
    to the user, so this is where model weights get downloaded. Anything
    printed here is progress reporting, not protocol traffic.
    """
    from ase.build import molecule

    from .uma_omol import make_calculator

    print("Preparing UMA (OMol25)...", flush=True)
    atoms = molecule("H2O")
    atoms.calc = make_calculator()
    atoms.get_potential_energy()
    print("UMA (OMol25) setup complete.")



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

    # Handlers are imported inside each branch so that a slow dependency is
    # only loaded by the feature that actually needs it.
    match args.feature:
        case "UMA-OMol":
            # Claim the protocol stream before importing the model, whose
            # dependencies may print as they load.
            protocol_out = _stdio.claim_stdout()
            from .uma_omol import run

            run(protocol_out)
