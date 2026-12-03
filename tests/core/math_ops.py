import pyobs
import numpy

val=[-230, 23]
cov=[(val[0]*5)**2, (val[1]*2)**2]

N=1000
tau=2.0

rng = pyobs.random.generator('Math')
data = rng.markov_chain(val,cov,tau,N)

obsA = pyobs.observable()
obsA.create('EnsA',data.flatten(),shape=(2,))
print(obsA)

data = rng.markov_chain(val,cov,tau,N)
obsB = pyobs.observable()
obsB.create('EnsB',data.flatten(),shape=(2,))

fcore = [
    lambda x,y: x+y,
    lambda x,y: x-y,
    lambda x,y: x*y,
    lambda x,y: x/y,
]

for f in fcore:
    [v0, e0] = (f(obsA,obsB)).error()
    g = pyobs.num_grad(obsA, lambda x: f(x, obsB.mean))
    g0 = pyobs.gradient(g)
    g = pyobs.num_grad(obsB, lambda x: f(obsA.mean, x))
    g1 = pyobs.gradient(g)
    [v1, e1] = pyobs.derobs([obsA, obsB], f(obsA.mean, obsB.mean), [g0,g1]).error()
    assert numpy.all(abs(v1-v0) < 1e-12)
    assert numpy.all(abs(e1/e0-1) < 1e-12)


vec = numpy.array([1,1])

funary = []
for f in fcore:
    for _f in [lambda x: f(x,vec), lambda x: f(vec, x)]:
        [v0, e0] = (_f(obsA)).error()
        g = pyobs.num_grad(obsA, _f)
        g0 = pyobs.gradient(g)
        [v1, e1] = pyobs.derobs([obsA], _f(obsA.mean), [g0]).error()
        assert numpy.all(abs(v1-v0) < 1e-12)
        assert numpy.all(abs(e1/e0-1) < 1e-12)



    
# scalar observable times / divided by an array -> vector observable
rng = pyobs.random.generator('math_ops-broadcast')
s = pyobs.observable()
s.create('S', rng.markov_chain(2.0, 0.01, 1.0, 500))
v = numpy.array([1.0, 2.0, 3.0])
[m, e] = s.error()
for r, ref_m, ref_e in [(s * v, m * v, e * v), (v * s, m * v, e * v), (s / v, m / v, e / v)]:
    [rm, re_] = r.error()
    assert r.shape == (3,)
    assert numpy.allclose(rm, ref_m) and numpy.allclose(re_, ref_e)

# absolute value: pyobs.abs and builtin abs, real and complex
x = pyobs.observable()
x.create('X', rng.markov_chain([-1.0, 2.0], [0.01, 0.01], 1.0, 500).flatten(), shape=(2,))
[xm, xe] = x.error()
for a in [pyobs.abs(x), abs(x)]:
    [am, ae] = a.error()
    assert numpy.allclose(am, numpy.abs(xm)) and numpy.allclose(ae, xe)
z = pyobs.observable()
zd = rng.markov_chain([1.0, 2.0], [0.01, 0.01], 1.0, 500) + 1j * rng.markov_chain([3.0, -1.0], [0.01, 0.01], 1.0, 500)
z.create('Z', zd.flatten(), shape=(2,))
ref = pyobs.sqrt(pyobs.real(z) * pyobs.real(z) + pyobs.imag(z) * pyobs.imag(z))
assert numpy.allclose(abs(z).mean, numpy.abs(z.mean))
assert numpy.allclose(pyobs.abs(z).error()[1], ref.error()[1])

# transpose as numpy: 1-D unchanged, 2-D swapped
assert x.T.shape == (2,)
y = pyobs.observable()
y.create('Y', rng.markov_chain(numpy.arange(6.0), 0.01 * numpy.ones(6), 1.0, 200).flatten(), shape=(2, 3))
assert y.T.shape == (3, 2) and y.T.T.shape == (2, 3)
assert numpy.allclose(y.T.mean, y.mean.T)
