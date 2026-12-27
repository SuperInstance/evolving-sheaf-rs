# Changelog

## 0.2.0

- Eigenvalues of larger graphs were wrong: the solver stopped after a fixed number of rotations without converging. It now sweeps until converged.
- A disconnected graph has `lambda1` = 0; before it reported the smallest positive eigenvalue.
- Missing vertices, non-finite weights and graphs too small to have a gap give NaN instead of panicking.
- `Graph::path` and `Graph::complete` accept 0 and 1 vertices. An empty trajectory, a zero-length interval and an out-of-range `StabilityMap::get` are handled.
- `VERSION` follows the package version.
