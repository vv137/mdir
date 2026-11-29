### Changed

- **`[barostat] work = "AUTO"` is the default** (#1084). It keeps `TROTTER` where the gain of one scaling on the pressure of the bonds that are not constrained is below its limit, and takes `EXACT` above it.
