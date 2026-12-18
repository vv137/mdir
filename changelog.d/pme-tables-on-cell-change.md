### Performance

- On a GPU, the per-axis tables of the PME influence function are computed only when their inputs change: once per run at a fixed cell, and after each change of the cell under a barostat, instead of at every evaluation. Results are bitwise unchanged (D[pme-tables-on-cell-change], #1162).
