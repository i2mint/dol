# About this build

This documentation was built on **2026-12-23 15:54 UTC** from commit 61bd839 on branch master, for **dol 0.4.17** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.4.17) is ahead of the latest release on PyPI (0.4.16): these docs describe unreleased code.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 61bd83928a0912d4e93d83a322a383417b1c6b08 |
| Branch              | master                                   |
| Tags at this commit | 0.4.17                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/dol            |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/dol                                                                    |
| Run          | 51373817314                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | da37f27a939df929c1c1c0f70e072e49746ba0e4 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.28  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #694191                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.4.16, older than the documented version (0.4.17).

## Reproduce

```bash
git clone https://github.com/i2mint/dol && cd dol
git checkout 61bd83928a0912d4e93d83a322a383417b1c6b08
pip install "epythet==0.2.28"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
