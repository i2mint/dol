# About this build

This documentation was built on **2026-12-24 08:31 UTC** from commit 1928248 on branch master, for **dol 0.4.19** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 1928248660a808de23bd4099f82fc6ce0343041d |
| Branch              | master                                   |
| Tags at this commit | 0.4.19                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/dol            |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/dol                                                                    |
| Run          | 51545694894                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | cf5a27c5768e58542f760af33c1ff12df338c289 (in the history of the built commit) |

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

Latest release: 0.4.19, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/dol && cd dol
git checkout 1928248660a808de23bd4099f82fc6ce0343041d
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
