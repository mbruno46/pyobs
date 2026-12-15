import pyobs
import numpy


def fails(f):
    try:
        f()
    except pyobs.PyobsError:
        return True
    return False


rng = pyobs.random.generator('create')
d0 = rng.markov_chain(0.5, 0.01**2, 4.0, 1000).flatten()
d1 = rng.markov_chain(0.5, 0.01**2, 4.0, 800).flatten()

# description as first positional argument
a = pyobs.observable('test')
assert a.description == 'test'
assert pyobs.observable(description='test').description == 'test'

# one-line creation, same result as the two-line version
a = pyobs.observable('test').create('A', d0)
assert isinstance(a, pyobs.observable)
b = pyobs.observable()
b.create('A', d0)
assert numpy.all(a.mean == b.mean)
assert numpy.all(a.error()[1] == b.error()[1])

# chaining replicas
a = pyobs.observable('test').create('A', d0, rname='r0').create('A', d1, rname='r1')
assert list(a.delta.keys()) == ['A:r0', 'A:r1']
assert abs(a.mean[0] - numpy.mean(numpy.r_[d0, d1])) < 1e-12

# create_from_cov and add_syst_err return the observable
c = pyobs.observable('cov').create_from_cov('c', [1.0, 2.0], [0.1**2, 0.2**2])
assert isinstance(c, pyobs.observable)
c = pyobs.observable().create('A', d0).add_syst_err('syst', [0.1])
assert isinstance(c, pyobs.observable)

# forbidden combinations
assert fails(lambda: pyobs.observable().create('A', d0).create_from_cov('c', 1.0, 0.1))
assert fails(lambda: pyobs.observable().create_from_cov('c', 1.0, 0.1).create('A', d0))
assert fails(lambda: pyobs.observable().create_from_cov('c', 1.0, 0.1).create_from_cov('d', 1.0, 0.1))
assert fails(lambda: pyobs.observable().create('A', d0).add_syst_err('s', [0.1]).create('A', d1, rname='r1'))

# derived observable with ensemble and covariance data
x = pyobs.observable().create('A', d0) * pyobs.observable().create_from_cov('c', 1.0, 0.1)
assert fails(lambda: x.create('A', d1, rname='r1'))
assert fails(lambda: x.create_from_cov('d', 1.0, 0.1))

# a different ensemble cannot be added (also to derived observables)
assert fails(lambda: pyobs.observable().create('A', d0).create('B', d1))
assert fails(lambda: (pyobs.observable().create('A', d0) * 2.0).create('B', d1))

# repeated create with a different shape
d2 = rng.markov_chain(0.5, 0.01**2, 4.0, 1000).flatten()
assert fails(lambda: pyobs.observable().create('A', d0).create('A', d2, rname='r1', shape=(2,)))
pyobs.observable().create('A', d2, shape=(2,)).create('A', d2, rname='r1', shape=(2,))

# data types and replicas
a = pyobs.observable().create('A', [1, 2, 3, 4])
assert a.mean.dtype == numpy.float64 and a.mean[0] == 2.5
a = pyobs.observable().create('A', numpy.array([True, False, True, True]))
assert a.mean[0] == 0.75
a = pyobs.observable().create('A', [[1.0, 2.0, 3.0], [4.0, 5.0]])
assert list(a.delta.keys()) == ['A:0', 'A:1'] and a.mean[0] == 3.0
a = pyobs.observable().create('A', [d0, d1 + 1j])
b = pyobs.observable().create('A', [d0 + 1j, d1])
assert a.mean.dtype == numpy.complex128 and b.mean.dtype == numpy.complex128
assert fails(lambda: pyobs.observable().create('A', ['a', 'b']))
assert fails(lambda: pyobs.observable().create('A', []))
assert fails(lambda: pyobs.observable().create('A', numpy.zeros((2, 2, 2))))
