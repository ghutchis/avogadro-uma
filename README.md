# avogadro-uma

Energies and geometry optimization in [Avogadro](https://two.avogadro.cc/) with
UMA, the Universal Model for Atoms from Meta's FAIR Chemistry team.

## Models

| Force field name | Trained on | For | Elements | Charge and spin |
| --- | --- | --- | --- | --- |
| UMA (OMol25) | OMol25, ωB97M-V/def2-TZVPD | molecules | 1–83 | yes |
| UMA (OMat24) | OMat24, PBE/PBE+U | inorganic crystals | 1–83, 89–94 | no (neutral only) |

Both use the same file, the `uma-s-1p2p1` checkpoint.

## Installing

In Avogadro, choose **Extensions → Plugin Manager → Install from directory**
and select this folder.

## Getting access to the model

The plugin does not include the model weights. Meta distributes them through
Hugging Face and asks each user to accept the license first. You only do this
once:

1. Create a Hugging Face account, open
   <https://huggingface.co/facebook/UMA>, accept the license and request
   access. Wait until the request is approved.
2. Create a token at <https://huggingface.co/settings/tokens>. A "Read" token
   works. A fine-grained token also needs the permission "Read access to
   contents of all public gated repos you can access".
3. In Avogadro, choose **Extensions → UMA → Set Up UMA Model…**, paste the
   token, and wait for the 2.3 GB download.

The token is used for that download only and is not saved. If you have already
logged in with `hf auth login`, or set `HF_TOKEN`, leave the field blank. In
that case the download may already have happened when the plugin was
installed.

After the download, calculations run offline. The files are kept in
`~/.cache/fairchem`, or in `FAIRCHEM_CACHE_DIR` if you set it.

According to Meta, access to the weights is not available in China, Russia,
Belarus or comprehensively sanctioned jurisdictions.

## Requirements

- macOS 14 or newer on Apple silicon, Linux x86_64 with glibc 2.28 or newer,
  or Windows. Only macOS has been tested.
- A CUDA GPU is used if there is one; otherwise the CPU.

Loading the model takes 5 to 15 seconds, longest the first time. Avogadro 2.1.0
waits only 5 seconds for a model to reply, so the first calculation may fail
there.

## Licenses

- This plugin: BSD 3-Clause (see [LICENSE](LICENSE)).
- [fairchem-core](https://github.com/facebookresearch/fairchem): MIT.
- UMA weights: FAIR Chemistry License v1 and its Acceptable Use Policy, shown
  on the [model page](https://huggingface.co/facebook/UMA). The weights are not
  distributed here.

## Development

```bash
pixi install
pixi run setup
pixi run test
```

- `_uma_server.py` — the energy models, over the `binary-v1` protocol. stdout
  carries only protocol frames.
- `weights.py` — finding and downloading the weights; it must not import torch
  or fairchem.
- `download.py` — the menu command; stdout carries only progress lines and one
  JSON result.

The model tests are skipped if the weights are not downloaded. No test
downloads them. `python scripts/check_in_avogadro.py --app
/path/to/Avogadro2.app` checks the installed plugin inside Avogadro.

Please report bugs at <https://github.com/ghutchis/avogadro-uma/issues>.
