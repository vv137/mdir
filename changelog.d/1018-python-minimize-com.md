### Fixed

- **Match center-of-mass removal defaults in `python_minimize.py` NVT comparison** (#1018). Removed the pre-D248 `ensemble.com_period = 0` override on the Python NVT stage so both Python and `mdir run` integrate the same dynamics under the D248 default, and tightened the NVT comparison to exact printed-digit agreement in both double and mixed precision.
