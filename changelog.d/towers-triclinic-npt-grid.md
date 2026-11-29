### Changed

- Extend the adaptive pressure-coupled TOWERS grid (D456) to triclinic cells. Moving builds allocate the nominal fine grid when it has at most one cell per atom and an axis can spare a bin, compute active bin counts from the current perpendicular face heights, and drop by one bin only on an axis that contracts past its cutoff boundary (D[towers-triclinic-npt-grid]).
