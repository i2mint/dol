# About this build

This documentation was built on **2026-12-24 08:38 UTC** from commit dc02300 on branch master, for **dol 0.4.21** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | dc023003de1b397aa1a953ff6ed35b0a2759ee89 |
| Branch              | master                                   |
| Tags at this commit | 0.4.21                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/dol            |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/dol                                                                    |
| Run          | 51546884137                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 9fbf37f3e5262dac1e60e97cd24018dc5895f7d7 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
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

Latest release: 0.4.21, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/dol && cd dol
git checkout dc023003de1b397aa1a953ff6ed35b0a2759ee89
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
