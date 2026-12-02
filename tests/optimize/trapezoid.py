import pyobs
import numpy

x = numpy.linspace(0.0, 1.0, 11)
yex = 1.0 + 2.0 * x + 3.0 * x**2

rng = pyobs.random.generator("trapezoid")
data = rng.markov_chain(yex, (0.01 * yex) ** 2, 2.0, 1000)
yobs = pyobs.observable()
yobs.create("test", data.flatten(), shape=(len(x),))

# trapezoid weights: the integral is linear in y
dx = numpy.diff(x)
w = numpy.zeros(len(x))
w[:-1] += 0.5 * dx
w[1:] += 0.5 * dx

I = pyobs.optimize.trapezoid(yobs, x)
[i, di] = I.error()
[j, dj] = (yobs @ w).error()
assert abs(i - j) < 1e-12
assert abs(di - dj) < 1e-12

# plain arrays; exact value of integral is 3, O(dx^2) correction is 0.005
assert abs(pyobs.optimize.trapezoid(yex, x) - 3.005) < 1e-12

# x with errors
xobs = pyobs.observable()
xobs.create("x", rng.markov_chain(x, 1e-6 + 0 * x, 2.0, 1000).flatten(), shape=(len(x),))
assert isinstance(pyobs.optimize.trapezoid(yex, xobs), pyobs.observable)

# mismatching shapes
try:
    pyobs.optimize.trapezoid(yobs[:-1], x)
    assert False
except pyobs.PyobsError:
    pass
