# About this build

This documentation was built on **2026-12-23 15:47 UTC** from commit 16ed4f6 on branch master, for **dol 0.4.16** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 16ed4f65992404ea8510a4637281ce46ad4f249d |
| Branch              | master                                   |
| Tags at this commit | 0.4.16                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/dol            |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/dol                                                                    |
| Run          | 51372148075                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 26d2a8db3a3ca7d8f233cdc9e37d851bfbbe4314 (in the history of the built commit) |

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

Latest release: 0.4.16, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/dol && cd dol
git checkout 16ed4f65992404ea8510a4637281ce46ad4f249d
pip install "epythet==0.2.28"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
