#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-uma/

"""UMA (OMol25) energy model, over the binary-v1 protocol.

The file has two halves. Everything above "the protocol loop" is the model and
is meant to be replaced; everything below it is plumbing that stays as it is.

Avogadro works in kJ/mol and Angstrom, and wants the *gradient* dE/dx, not the
force. Getting either of those wrong shows up as an optimizer that runs uphill.
"""

import json
import sys

import numpy as np
from ase import Atoms
from ase.cell import Cell
from ase.calculators.emt import EMT


from avogadro.energy import EnergyServer

# =========================================================================
# The model
# =========================================================================

# ASE reports eV and eV/Angstrom.
_EV_TO_KJ_MOL = 96.4853321


def make_calculator():
    """Build the ASE calculator this model wraps.

    EMT is bundled with ASE and runs immediately, which makes the generated
    plugin testable, but it is only parameterised for a handful of elements.
    Replace it with the real thing, e.g.

        from mace.calculators import mace_off
        return mace_off(default_dtype="float32", device="cpu")

    and update support.elements in pyproject.toml to match. If the calculator
    is expensive to construct, build it once here rather than per request.
    """
    return EMT()


def _prepare(mol_cjson, options):
    """Set up the ASE Atoms object the request loop will move around."""
    numbers = np.array(mol_cjson["atoms"]["elements"]["number"])
    coords = np.array(
        mol_cjson["atoms"]["coords"]["3d"], dtype=float
    ).reshape(-1, 3)

    # num_atoms must be the full count Avogadro sent: it is the atom count in
    # every binary frame, in both directions, images included.
    num_atoms = len(numbers)

    # For a periodic system Avogadro includes image atoms, whose fractional
    # coordinates sit at ~1.0 and which are duplicates of the atoms at 0.0.
    # Handing those to a calculator double counts them, so keep a mask and use
    # it to translate between Avogadro's atom list and ASE's.
    keep = np.ones(num_atoms, dtype=bool)

    if "unitCell" in mol_cjson:
        fractional = mol_cjson["atoms"]["coords"].get("3dFractional", [])
        if fractional:
            frac = np.array(fractional, dtype=float).reshape(-1, 3)
            keep = ~np.any(np.abs(frac - 1.0) < 1e-4, axis=1)

        lattice = np.array(
            mol_cjson["unitCell"]["cellVectors"], dtype=float
        ).reshape(3, 3)
        atoms = Atoms(
            numbers[keep], coords[keep], cell=Cell(lattice), pbc=True
        )
    else:
        atoms = Atoms(numbers[keep], coords[keep], pbc=False)

    atoms.calc = make_calculator()
    return {"atoms": atoms, "keep": keep, "num_atoms": num_atoms}


def _energy(model, coords):
    """Energy in kJ/mol for one geometry, shape (num_atoms, 3) in Angstrom."""
    model["atoms"].set_positions(coords[model["keep"]])
    return float(model["atoms"].get_total_energy()) * _EV_TO_KJ_MOL


def _energy_and_gradient(model, coords):
    """Energy and dE/dx, in kJ/mol and kJ/mol/Angstrom."""
    atoms = model["atoms"]
    atoms.set_positions(coords[model["keep"]])

    energy = float(atoms.get_total_energy()) * _EV_TO_KJ_MOL

    # ASE returns forces, and force = -gradient. The gradient goes back at the
    # full atom count, with zeros for the image atoms ASE never saw.
    gradient = np.zeros((model["num_atoms"], 3), dtype=np.float64)
    gradient[model["keep"]] = atoms.get_forces() * -_EV_TO_KJ_MOL
    return energy, gradient



# =========================================================================
# The protocol loop
# =========================================================================


def _respond(model, request):
    """Answer one request with exactly one response frame."""

    # The fused request is what the optimizer sends, and answering it with one
    # evaluation instead of two is most of the win.
    if request.wants_energy_and_gradient:
        energy, gradient = _energy_and_gradient(model, request.coords)
        request.send_energy_and_gradient(energy, gradient)
    elif request.wants_gradient:
        request.send_gradient(_energy_and_gradient(model, request.coords)[1])
    else:
        request.send_energy(_energy(model, request.coords))


def run(protocol_out):
    """Serve requests, writing response frames to `protocol_out`."""
    # Avogadro sends one compact JSON line, then switches the same pipe to
    # binary frames. Read it from sys.stdin.buffer rather than sys.stdin: the
    # text wrapper reads ahead, and would swallow the first binary frame.
    bootstrap = json.loads(sys.stdin.buffer.readline())
    mol_cjson = bootstrap["cjson"]

    # Also available in the bootstrap, whether or not this model uses them:
    #   bootstrap["charge"]         total charge
    #   bootstrap["spin"]           total spin multiplicity
    #   bootstrap["selectedAtoms"]  indices the user has selected
    #   bootstrap["options"]        values from a user-options dialog
    options = bootstrap.get("options", {})

    model = _prepare(mol_cjson, options)

    # The loop ends when Avogadro closes stdin, which is how the model gets
    # unloaded. Only frames are written to
    # protocol_out; stdout itself now points at stderr.
    with EnergyServer(
        sys.stdin.buffer, protocol_out, model["num_atoms"]
    ) as server:
        for request in server.requests():
            try:
                _respond(model, request)
            except Exception as error:  # noqa: BLE001
                # Report the failure in-band and keep serving. Letting the
                # exception escape kills the process, and Avogadro sees only a
                # model that stopped answering.
                request.send_error(str(error))
