# Fix the signs of `Complex.cosh` and `Complex.sinh` near the overflow boundary

This repository is swift-numerics. In the `ComplexModule` module
(`Sources/ComplexModule/Complex+ElementaryFunctions.swift`), the static functions
`Complex<RealType>.cosh(_ z: Complex) -> Complex` and `Complex<RealType>.sinh(_ z: Complex) -> Complex`
have a special path for arguments whose real part is so large in magnitude
(`|x| >= -log(ulpOfOne)`) that `exp(|x|)` could overflow although the result is finite. That path builds
the result as a unit phase multiplied by `exp(|x|/2)` and then by `exp(|x|/2)/2`, so that it does not
overflow early.

For `z = x + iy`:

- `cosh(z) = cosh(x)·cos(y) + i·sinh(x)·sin(y)`
- `sinh(z) = sinh(x)·cos(y) + i·cosh(x)·sin(y)`

and for large `|x|`, `cosh(x) ≈ exp(|x|)/2` while `sinh(x) ≈ sign(x)·exp(|x|)/2`. On the large-`|x|` path
the current code gets the signs wrong when `x` is negative: `cosh` returns an imaginary part with the sign of
`sin(y)` instead of `sign(x)·sin(y)`, and `sinh` negates both components instead of only the real part.

Fix both functions so that on this path, for every combination of the signs of `x` and `y`:

- `cosh(z)` has real part `≈ exp(|x|)/2·cos(y)` and imaginary part `≈ sign(x)·exp(|x|)/2·sin(y)`;
- `sinh(z)` has real part `≈ sign(x)·exp(|x|)/2·cos(y)` and imaginary part `≈ exp(|x|)/2·sin(y)`.

The magnitudes must stay as they are now, and results that are finite must not overflow: for
`x = ±(log(greatestFiniteMagnitude) + log(2.25))` and `y = ±π/4`, with both `Float` and `Double`, each
component must be approximately `±greatestFiniteMagnitude/√2·(9/8)` with the signs above. Results for
smaller `|x|` and for non-finite inputs must not change, and the public API stays the same.
