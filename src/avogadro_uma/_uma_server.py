#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-uma/

"""The UMA energy models, over the binary-v1 protocol.

Avogadro works in kJ/mol and Angstrom, and wants the gradient dE/dx.
"""

import json
import os
import sys

import numpy as np
from ase import Atoms
from ase.cell import Cell
from avogadro.energy import EnergyServer

# eV -> kJ/mol
_EV_TO_KJ_MOL = 96.4853321

# "charge_spin" marks tasks that are told the total charge and multiplicity.
MODELS = {
    "UMA-OMol": {"task": "omol", "charge_spin": True},
    "UMA-OMat": {"task": "omat", "charge_spin": False},
}


def make_calculator(task):
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    from .weights import MODEL_NAME

    predictor = pretrained_mlip.get_predict_unit(
        MODEL_NAME,
        inference_settings="single_point_fp64",
        # Never MPS: no float64.
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    return FAIRChemCalculator(predictor, task_name=task)


def _load(identifier, atoms):
    """Attach the calculator, or return why that is not possible."""
    try:
        from . import weights

        # Before torch and fairchem, so a missing download is reported fast.
        if not weights.is_cached():
            return (
                "The UMA model has not been downloaded yet. Use "
                f"{weights.MENU}"
            )
        atoms.calc = make_calculator(MODELS[identifier]["task"])
    except Exception as error:  # noqa: BLE001
        return f"Could not load the UMA model: {error}"
    return None


def run(identifier, protocol_out):
    """Serve requests, writing response frames to `protocol_out`."""
    # Energy calculations never touch the network. Set before huggingface_hub
    # is imported, which reads it once.
    os.environ["HF_HUB_OFFLINE"] = "1"

    # Read the bootstrap line from the binary buffer, never the text wrapper.
    bootstrap = json.loads(sys.stdin.buffer.readline())
    mol_cjson = bootstrap["cjson"]

    numbers = np.array(mol_cjson["atoms"]["elements"]["number"])
    coords = np.array(
        mol_cjson["atoms"]["coords"]["3d"], dtype=float
    ).reshape(-1, 3)
    # num_atoms must be the full count Avogadro uses in every binary frame.
    num_atoms = len(numbers)

    # Avogadro includes periodic image atoms at fractional coordinate ~1.0;
    # drop them for the calculator and put zero gradients back for them.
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
        atoms = Atoms(numbers, coords, pbc=False)

    if MODELS[identifier]["charge_spin"]:
        # "spin" is the total multiplicity (2S+1) on both sides.
        charge = bootstrap.get("charge", 0)
        spin = bootstrap.get("spin", 1)
        atoms.info["charge"] = int(round(float(charge)))
        atoms.info["spin"] = max(1, int(round(float(spin))))

    failure = _load(identifier, atoms)

    with EnergyServer(sys.stdin.buffer, protocol_out, num_atoms) as server:
        for request in server.requests():
            if failure:
                request.send_error(failure)
                continue
            try:
                atoms.set_positions(request.coords[keep])
                both = request.wants_energy_and_gradient
                # One model evaluation gives both; ASE caches the results.
                if both or request.wants_gradient:
                    gradient = np.zeros((num_atoms, 3), dtype=np.float64)
                    gradient[keep] = atoms.get_forces() * -_EV_TO_KJ_MOL
                if both or not request.wants_gradient:
                    energy = float(atoms.get_potential_energy())
                    energy *= _EV_TO_KJ_MOL
                if both:
                    request.send_energy_and_gradient(energy, gradient)
                elif request.wants_gradient:
                    request.send_gradient(gradient)
                else:
                    request.send_energy(energy)
            except Exception as error:  # noqa: BLE001
                # Report in-band and keep serving.
                request.send_error(str(error))
