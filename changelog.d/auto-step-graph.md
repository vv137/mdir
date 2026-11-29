### Fixed

- **`step_graph = "AUTO"` resolves to `"SPANS"` where GRAPH is not eligible** (the groups, the matrix, and the other refusals of GRAPH), and records the refusal in `graph_refusal`. Before, it resolved to `"LAUNCH"` and turned the recorded spans off (D[auto-step-graph], #1082).
