# About this build

This documentation was built on **2026-12-23 15:15 UTC** from commit 69a2b96 on branch master, for **dol 0.4.14** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 69a2b96d70b97c7e079d3ae0dd20009a40d7aa5e |
| Branch              | master                                   |
| Tags at this commit | 0.4.14                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/dol            |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/dol                                                                    |
| Run          | 51365747423                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 9a6a92742c8ee0fe1b556700400a9e89627244dc (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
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

Latest release: 0.4.14, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/dol && cd dol
git checkout 69a2b96d70b97c7e079d3ae0dd20009a40d7aa5e
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
