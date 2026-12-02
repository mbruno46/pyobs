import pyobs
import numpy

T, N = 8, 400
rng = pyobs.random.generator("two_point")
d1 = rng.markov_chain(numpy.linspace(1, 2, T), 0.01 * numpy.ones(T), 1.0, N)
d2 = rng.markov_chain(numpy.linspace(3, 1, T), 0.04 * numpy.ones(T), 1.0, N)

op1 = pyobs.observable()
op1.create("A", d1.flatten(), shape=(T,))
op2 = pyobs.observable()
op2.create("A", d2.flatten(), shape=(T,))

# reference: C(t) = 1/T sum_x < dO1(x+t) dO2(x) >, with dO = O - <O>
D1, D2 = d1 - d1.mean(axis=0), d2 - d2.mean(axis=0)
ref = [numpy.mean([D1[:, (x + t) % T] * D2[:, x] for x in range(T)]) for t in range(T)]

corr = pyobs.qft.correlators.two_point_correlator(op1, op2)
assert corr.shape == (T,)
assert not numpy.iscomplexobj(corr.mean)  # real operators -> real correlator
assert numpy.allclose(corr.mean, ref, atol=1e-14)
[_, dc] = corr.error()
assert numpy.all(dc.real > 0)

# with all sources: averaging over the source position gives back C(t)
corrs = pyobs.qft.correlators.two_point_correlator(op1, op2, sources=True)
assert corrs.shape == (T, T)
assert numpy.allclose(corrs.mean.mean(axis=1), corr.mean, atol=1e-14)

# subset of separations
seps = [0, 2]
corrs2 = pyobs.qft.correlators.two_point_correlator(op1, op2, sources=True, separations=seps)
assert numpy.allclose(corrs2.mean, corrs.mean[seps, :], atol=1e-14)

# input checks
op3 = pyobs.observable()
op3.create("B", d2.flatten(), shape=(T,))
op4 = op1 + op3  # two ensembles
for a, b in [(op1, op3), (op1, op1[0:4]), (op1, op4), (op4, op1)]:
    try:
        pyobs.qft.correlators.two_point_correlator(a, b)
        assert False
    except pyobs.PyobsError:
        pass

# complex operators: op2 is conjugated, with and without sources
z1, z2 = d1 + 1j * d2, d2 - 0.5j * d1
opz1 = pyobs.observable()
opz1.create("A", z1.flatten(), shape=(T,))
opz2 = pyobs.observable()
opz2.create("A", z2.flatten(), shape=(T,))
Z1, Z2 = z1 - z1.mean(axis=0), z2 - z2.mean(axis=0)
ref = [numpy.mean([Z1[:, (x + t) % T] * Z2[:, x].conj() for x in range(T)]) for t in range(T)]
corr = pyobs.qft.correlators.two_point_correlator(opz1, opz2)
assert numpy.allclose(corr.mean, ref, atol=1e-14)
corrs = pyobs.qft.correlators.two_point_correlator(opz1, opz2, sources=True)
assert numpy.allclose(corrs.mean.mean(axis=1), corr.mean, atol=1e-14)
