# V10.4a follow-up checks

Use a separate environment. The additional macOS arm64 lock includes the project
pins, the BigQuery client for simulated preflight tests, and pymongo for decoding
the public BSON archive. Do not copy local macOS packages to Jupyter. The original
Workbench scripts, deployed before these local setup changes, remain archived.

Run from the repository root. No cloud credentials or live requests are needed for tests.

```sh
uv venv --python 3.13.13 ../.venv-codas-m01
py=../.venv-codas-m01/bin/python
uv pip install --python "$py" --only-binary :all: -r docs/requirements-m01-macos-py313.txt
uv pip check --python "$py"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m pytest -q tests/test_v10*.py tests/test_mixed.py tests/test_agent*.py tests/test_v6_upgrades.py tests/test_v7_upgrades.py
```

The public study can be reproduced separately outside Workbench using the
[original LifeSnaps v4 archive](https://doi.org/10.5281/zenodo.7229547)
by Yfantidou et al. (CC BY 4.0). Supply the ZIP unchanged to the reader.
The published checksum is checked before analysis.

```sh
"$py" -m scripts.aou.m01_lifesnaps /path/to/rais_anonymized.zip
```

The reader decodes only the steps type, keeps the first 112 calendar days with
gaps intact, removes conflicting minutes, and emits aggregate support and any
permitted estimates. No cross-study identifiers. See protocols/v104a_order.md.
The local archive was removed after processing. The supplemental Workbench
diagnostics were run once inside the existing discovery environment. Never use
a legacy analysis runner to reproduce these checks.
