# tests

`test_udcp.py` tests the set definitions, the cost re-draw and the pairing in src/udcp (12 tests). `test_spread.py` tests the AMENDMENT-1 sweep code in src/udcp/spread.py (13 tests). 25 of 25 passed on 14 Dec, in environment/.venv and in a fresh venv. It uses small synthetic arrays and needs no downloaded data. Run from the package folder:

```
environment/.venv/bin/python -B -m pytest -q -p no:cacheprovider tests
```
