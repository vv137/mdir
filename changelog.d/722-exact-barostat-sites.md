### Fixed

- **Exact barostat work places and spreads virtual sites in the trial cell** (#722). In double precision, `[barostat] work = "EXACT"` previously passed the entry cell instead of the scaled trial cell to virtual-site placement and force spreading during the trial evaluation, which shifted extra points on molecules straddling a periodic boundary by the change of the cell.
