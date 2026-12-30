"""Tests that run the UMA models. Skipped when the weights are not cached.

Loading a model takes a while, so each launch answers many requests.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from avogadro.energy import (
    FLAG_REQUEST_ENERGY_AND_GRADIENT,
    FLAG_REQUEST_GRADIENT,
)
from avogadro_uma import weights

from conftest import (
    IDENTIFIERS,
    NOISY_LAUNCH,
    ModelError,
    coordinates,
    exchange,
    image_mask,
    load,
)

pytestmark = pytest.mark.skipif(
    not weights.is_cached(), reason="the UMA weights are not downloaded"
)

HARTREE_KJ_MOL = 2625.49964
STEP = 1.0e-4


def run(bootstrap, requests, identifier, **kwargs):
    responses = exchange(bootstrap, requests, identifier, **kwargs)
    errors = [r for r in responses if isinstance(r, ModelError)]
    assert not errors, errors[0]
    return responses


@pytest.fixture(scope="module", params=IDENTIFIERS)
def identifier(request):
    return request.param


@pytest.fixture(scope="module")
def water(identifier):
    """Every water request, through one launch with noise on stdout."""
    coords = coordinates(load("water"))
    stretched = coords.copy()
    stretched[1] *= 1.1

    requests = [
        (coords, 0),
        (coords, FLAG_REQUEST_GRADIENT),
        (coords, FLAG_REQUEST_ENERGY_AND_GRADIENT),
        (stretched, 0),
        (coords, 0),
        (coords + 3.0, 0),
    ]
    for index in range(coords.size):
        for sign in (+1, -1):
            displaced = coords.copy()
            displaced.flat[index] += sign * STEP
            requests.append((displaced, 0))

    energy, gradient, fused, other, again, moved, *displaced = run(
        load("water"), requests, identifier, launch=NOISY_LAUNCH
    )
    return SimpleNamespace(
        coords=coords,
        energy=energy,
        gradient=gradient,
        fused=fused,
        stretched=other,
        again=again,
        moved=moved,
        displaced=displaced,
        stderr=exchange.stderr,
    )


@pytest.fixture(scope="module")
def copper(identifier):
    """Every copper request, through one launch."""
    bootstrap = load("copper")
    coords = coordinates(bootstrap)
    lattice_a = np.array(
        bootstrap["cjson"]["unitCell"]["cellVectors"][0:3], dtype=float
    )
    energy, gradient, moved = run(
        bootstrap,
        [
            (coords, 0),
            (coords, FLAG_REQUEST_GRADIENT),
            (coords + lattice_a, 0),
        ],
        identifier,
    )
    return SimpleNamespace(
        bootstrap=bootstrap,
        coords=coords,
        energy=energy,
        gradient=gradient,
        moved=moved,
    )


def test_energy_request_returns_a_finite_number(water):
    assert isinstance(water.energy, float)
    assert np.isfinite(water.energy)


def test_stray_stdout_output_does_not_corrupt_the_protocol(water):
    # exchange() decodes frames strictly, so the fixture already failed if any
    # noise reached the protocol stream. It went to stderr instead.
    assert "Downloading model weights" in water.stderr


def test_gradient_has_one_vector_per_atom(water):
    assert water.gradient.shape == water.coords.shape
    assert np.all(np.isfinite(water.gradient))


def test_fused_request_agrees_with_the_separate_ones(water):
    assert water.fused[0] == pytest.approx(water.energy)
    assert water.fused[1] == pytest.approx(water.gradient)


def test_the_model_stays_up_across_requests(water):
    assert water.energy != pytest.approx(water.stretched, rel=1e-9)
    # No state leaks between requests: the same geometry gives the same energy.
    assert water.energy == pytest.approx(water.again)


def test_energy_is_translation_invariant(water):
    assert water.energy == pytest.approx(water.moved)


def test_gradient_matches_finite_differences(water):
    """The gradient is dE/dx, not the force. A sign error shows up here."""
    energies = np.array(water.displaced).reshape(-1, 2)
    numerical = (energies[:, 0] - energies[:, 1]) / (2.0 * STEP)

    assert water.gradient.ravel() == pytest.approx(
        numerical, rel=1e-4, abs=1e-3
    )


def test_periodic_energy_is_finite(copper):
    assert np.isfinite(copper.energy)


def test_gradient_covers_every_atom_avogadro_sent(copper):
    images = image_mask(copper.bootstrap)
    assert copper.gradient.shape == copper.coords.shape
    assert np.all(copper.gradient[images] == 0.0)
    assert np.all(np.isfinite(copper.gradient))


def test_energy_is_invariant_under_a_lattice_translation(copper):
    assert copper.energy == pytest.approx(copper.moved)


def test_water_energy_is_absolute(water, identifier):
    if identifier != "UMA-OMol":
        pytest.skip("only OMol25 gives DFT total energies")
    assert -76.5 < water.energy / HARTREE_KJ_MOL < -76.3


def test_charge_and_spin_reach_the_model():
    """The OH radical and the hydroxide anion differ only in charge and spin."""
    energies = []
    for charge, spin in ((0, 2), (-1, 1)):
        bootstrap = load("water")
        bootstrap["cjson"] = {
            "atoms": {
                "elements": {"number": [8, 1]},
                "coords": {"3d": [0.0, 0.0, 0.0, 0.0, 0.0, 0.97]},
            }
        }
        bootstrap.update(charge=charge, spin=spin)
        coords = coordinates(bootstrap)
        energies += run(bootstrap, [(coords, 0)], "UMA-OMol")

    # The electron affinity of OH is about 1.8 eV (176 kJ/mol).
    assert energies[0] - energies[1] > 50.0
