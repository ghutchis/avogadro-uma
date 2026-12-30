"""Tests of downloading and of missing weights. None needs the real weights,
and none may touch the network."""

import errno
import json
import subprocess
import sys

import httpx2
import huggingface_hub
import pytest
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
)

from avogadro.energy import FLAG_REQUEST_GRADIENT
from avogadro_uma import weights

from conftest import (
    IDENTIFIERS,
    ModelError,
    coordinates,
    exchange,
    load,
    offline_env,
)

TOKEN = "hf_secretTYPEDtoken"
STORED = "hf_secretSTOREDtoken"


def http_error(status, cls=HfHubHTTPError):
    request = httpx2.Request("GET", "https://huggingface.co")
    response = httpx2.Response(status, request=request)
    return cls(f"HTTP {status} for {TOKEN}", response=response)


def raiser(error):
    def fail(*args, **kwargs):
        raise error

    return fail


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A fake Hugging Face with an empty cache; records the tokens used."""
    monkeypatch.setenv("FAIRCHEM_CACHE_DIR", str(tmp_path))
    calls = []

    def record(name):
        def call(*args, **kwargs):
            calls.append((name, kwargs["token"]))

        return call

    for name in ("whoami", "auth_check", "hf_hub_download"):
        monkeypatch.setattr(huggingface_hub, name, record(name))
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: STORED)
    return calls


def failure(token=TOKEN):
    with pytest.raises(weights.DownloadError) as caught:
        weights.download(token, progress=lambda *args: None)
    message = str(caught.value)
    assert TOKEN not in message and STORED not in message
    # The original error, which may name the token, is not chained.
    assert caught.value.__suppress_context__ or caught.value.__context__ is None
    return message


def test_success_downloads_every_file_with_the_typed_token(hub):
    weights.download(f"  {TOKEN}\n", progress=lambda *args: None)

    assert {token for _, token in hub} == {TOKEN}
    assert [name for name, _ in hub].count("hf_hub_download") == 3


def test_blank_token_falls_back_to_the_existing_login(hub):
    weights.download("", progress=lambda *args: None)

    assert {token for _, token in hub} == {STORED}


def test_no_token(hub, monkeypatch):
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)

    assert failure("") == weights.NO_TOKEN
    assert not hub


def test_invalid_token(hub, monkeypatch):
    monkeypatch.setattr(huggingface_hub, "whoami", raiser(http_error(401)))

    assert failure() == weights.BAD_TOKEN


@pytest.mark.parametrize("name", ["auth_check", "hf_hub_download"])
def test_access_not_granted(hub, monkeypatch, name):
    error = http_error(403, GatedRepoError)
    monkeypatch.setattr(huggingface_hub, name, raiser(error))

    assert failure() == weights.NO_ACCESS


@pytest.mark.parametrize(
    "error",
    [
        httpx2.ConnectError("refused"),
        ConnectionError("reset"),
        LocalEntryNotFoundError("no connection"),
    ],
)
def test_network_failure(hub, monkeypatch, error):
    monkeypatch.setattr(huggingface_hub, "whoami", raiser(error))

    assert failure() == weights.NETWORK


def test_disk_full(hub, monkeypatch):
    error = OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", raiser(error))

    assert failure().startswith("Not enough disk space")


def test_not_enough_free_space_stops_before_downloading(hub, monkeypatch):
    monkeypatch.setattr(weights, "_free_bytes", lambda path: 1000)

    assert failure().startswith("Not enough disk space")
    assert not hub


def test_other_errors_are_redacted(hub, monkeypatch):
    error = RuntimeError(f"bad header {TOKEN}")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", raiser(error))

    assert "bad header ***" in failure()


def test_progress_is_reported_in_megabytes():
    reports = []
    bar_class = weights._progress_bar(lambda *args: reports.append(args))

    with bar_class(total=2_300_000_000) as bar:
        bar.update(1_000_000_000)
        bar.update_transfer(5)
        bar.update(1_300_000_000)
    with bar_class(total=1000) as small:
        small.update(1000)

    assert [report[1:] for report in reports] == [(1000, 2300), (2300, 2300)]


# --- whole processes -------------------------------------------------------


def fake_cache(root):
    repo = root / "models--facebook--UMA"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("0" * 40)
    for subfolder, filename in weights.FILES:
        folder = repo / "snapshots" / ("0" * 40) / subfolder
        folder.mkdir(parents=True, exist_ok=True)
        (folder / filename).write_text("")


def command(env, options):
    return subprocess.run(
        [sys.executable, "-c", "from avogadro_uma import main; main()"]
        + ["download", "--lang", "en"],
        input=json.dumps({"options": options}).encode(),
        capture_output=True,
        env=env,
        timeout=120,
    )


def test_command_prints_one_json_object(tmp_path):
    process = command(offline_env(tmp_path), {"Hugging Face token": ""})

    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == {"error": weights.NO_TOKEN}


def test_command_progress_and_unreachable_server(tmp_path):
    env = offline_env(tmp_path)
    env["AVO_PROGRESS_PROTOCOL"] = "1"
    env["HF_HUB_OFFLINE"] = "1"  # the command ignores this
    process = command(env, {"Hugging Face token": TOKEN})

    assert process.returncode == 0, process.stderr
    *progress, result = map(json.loads, process.stdout.splitlines())
    assert progress and all(list(line) == ["avogadro"] for line in progress)
    assert result == {"error": weights.NETWORK}
    assert TOKEN.encode() not in process.stdout + process.stderr
    # Nor saved anywhere under the plugin's or Hugging Face's folders.
    for path in tmp_path.rglob("*"):
        assert not path.is_file() or TOKEN.encode() not in path.read_bytes()


def test_command_when_already_downloaded(tmp_path):
    env = offline_env(tmp_path)
    fake_cache(tmp_path / "fairchem")
    process = command(env, {})

    assert "already downloaded" in json.loads(process.stdout)["message"]


def test_setup_without_a_token_succeeds(tmp_path):
    process = subprocess.run(
        [sys.executable, "-c", "from avogadro_uma import setup; setup()"],
        capture_output=True,
        env=offline_env(tmp_path),
        timeout=120,
    )

    assert process.returncode == 0, process.stderr
    assert b"Set Up UMA Model" in process.stdout


@pytest.mark.parametrize("identifier", IDENTIFIERS)
def test_missing_weights_returns_error_frames(tmp_path, identifier):
    water = load("water")
    coords = coordinates(water)
    responses = exchange(
        water,
        [(coords, 0), (coords, FLAG_REQUEST_GRADIENT)],
        identifier,
        env=offline_env(tmp_path),
    )

    for response in responses:
        assert isinstance(response, ModelError)
        assert weights.MENU in response
    assert exchange.seconds < 5.0
