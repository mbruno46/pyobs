# Roadmap

Planned work and known open points. Items move to the CHANGELOG once released.

## Planned features
- Jackknife error support
- Exponential tail in the Gamma method
- Matrix-free gradients: redesign with a memory budget (gradient computed in
  blocks of columns); final API of `set_matrixfreegrad` (experimental since 1.5.6)
- `observable.create` / `create_from_cov` return the observable (one-line creation)
- CI: run the tests on pull requests; whole suite in matrix-free mode

## Known issues
- `pyobs.linalg.eigLR`: eigenvector derivatives wrong for N >= 3 (non-symmetric),
  eigenvalue derivatives wrong for complex matrices; tests only cover 2x2
- `pyobs.linalg.eig` with complex symmetric (non-Hermitian) input: to be checked
- `pyobs.arccos` returns arcsin (generator entry); unary tests compare only errors

## pyobs 2.0
- `obs.real` / `obs.imag` become properties (`obs.real()` / `obs.imag()` deprecated in 1.5.6)

## Under consideration
- numpy-like indexing: `obs[...]` dropping integer-indexed axes (e.g. `obs[1, :]` with
  shape `(4,)` instead of `(1, 4)`); today pyobs keeps all axes, by design
