import pyobs
import numpy

pyobs.set_verbose('error')

val=0.5
sig=val*0.01

N=1000
tau=0.0

rng = pyobs.random.generator(67)

for tau, N in zip([0.0,4.0],[10000,4000]):
    data = rng.markov_chain(val,sig**2,tau,N)
    obsA = pyobs.observable()
    obsA.create('EnsA',data)

    [a,da] = obsA.error()
    dda = obsA.error_of_error()
    assert abs(a-val) < da
    assert abs(da - sig) < dda
    print(f'Estimated error {da[0]:g} vs expeceted {sig:g}')

_tau = obsA.tauint()
assert abs(_tau['EnsA'][0]-tau) < 1.5*_tau['EnsA'][1]

obsA.variance()
# error of the error at fixed window W: Wolff's formula sqrt(2(2W+1)/N)/2 relative error
data = rng.markov_chain(val, sig**2, 0.0, N)
obsA = pyobs.observable()
obsA.create('EnsA', data)
for W in [0, 3]:
    einfo = {'EnsA': pyobs.errinfo(W=W, gamma_bias=False)}
    [_, da] = obsA.error(errinfo=einfo)
    dda = obsA.error_of_error(errinfo=einfo)
    assert abs(dda / da - 0.5 * numpy.sqrt(2 * (2 * W + 1) / N)) < 1e-12

# no fluctuations, e.g. vanishing imaginary part of a complex observable
obsB = pyobs.observable()
obsB.create('EnsA', data.astype(complex))
[b, db] = obsB.error()
assert db.imag == 0.0
assert abs(db.real - obsA.error()[1]) < 1e-12

# Gamma-bias correction (Wolff): C_F(W) -> C_F(W) (1 + (2W+1)/N)
data = rng.markov_chain(val, sig**2, 4.0, N)
obsA = pyobs.observable()
obsA.create('EnsA', data)
for W in [0, 10]:
    [_, e1] = obsA.error(errinfo={'EnsA': pyobs.errinfo(W=W)})
    [_, e0] = obsA.error(errinfo={'EnsA': pyobs.errinfo(W=W, gamma_bias=False)})
    assert abs(e1**2 / e0**2 - 1 - (2 * W + 1) / N) < 1e-12

# with holes in the MC history only lags with data enter the sum: the number
# of Gamma terms is counted on the available lags, not on the value of W
icnfg = [10 * k + j for k in range(100) for j in (0, 1)]
obsB = pyobs.observable()
obsB.create('EnsB', rng.markov_chain(val, sig**2, 2.0, len(icnfg)), icnfg=icnfg)
v = pyobs.core.error.var(obsB, 'EnsB', 1.5, 0)
assert v.x[:5] == [0, 1, 9, 10, 11]
assert numpy.all(v.npts[:5] == [1, 3, 5, 7, 9])

# very few configurations: only lag 0 available, W = 0 (used to raise UnboundLocalError)
obsF = pyobs.observable()
obsF.create('EnsF', [1.0, 2.0])
[_, eF] = obsF.error()
[_, eF0] = obsF.error(errinfo={'EnsF': pyobs.errinfo(W=0)})
assert numpy.isfinite(eF[0]) and eF[0] > 0 and abs(eF[0] - eF0[0]) < 1e-12
