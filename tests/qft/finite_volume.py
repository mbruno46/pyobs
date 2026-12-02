import numpy
from scipy.integrate import quad

import pyobs

qc = pyobs.qft.finite_volume.quantization_condition_2to2
qcond2 = qc.single_channel(qc.com_frame(), 4, 1)

def tandelta(E):
    a = 0.220
    s = E**2
    return (1 - 4/s)**0.5 * a

qcond2.En(tandelta, 1)

en = qcond2.get_energy(tandelta)
for i in range(5):
    print(i, next(en))

# energies satisfy the quantization condition: tan(phi(E_n)) = tan(delta(E_n))
for E in qcond2.get_energy(tandelta):
    assert abs(numpy.tan(qcond2.phi(E)) - tandelta(E)) < 1e-8
    if E > 6:
        break

# derivative of phi vs finite differences
E0, h = 3.0, 1e-5
dphi = (qcond2.phi(E0 + h) - qcond2.phi(E0 - h)) / (2 * h)
assert abs(qcond2.der_phi(E0) / dphi - 1) < 1e-6

# non-existing state (7 is not a sum of 3 squares), pole of zeta00
assert qcond2.En(tandelta, 7) is None
assert qcond2.frame(1.0) == numpy.inf

try:
    qc.moving_frame([0, 0, 1])
    assert False
except pyobs.PyobsError:
    pass

# pyobs backend: error propagation through phi
qcobs = qc.single_channel(qc.com_frame(), 4, 1, backend="pyobs")
rng = pyobs.random.generator("finite_volume")
Eobs = pyobs.observable()
Eobs.create("A", rng.markov_chain(E0, 1e-4, 1.0, 1000))
[p, dp] = qcobs.phi(Eobs).error()
[e, de] = Eobs.error()
assert abs(p - qcond2.phi(e[0])) < 1e-12
assert abs(dp - abs(qcond2.der_phi(e[0])) * de) < 1e-10


# zeta00: independent of the splitting parameter mu; second derivative
Zeta00 = pyobs.qft.finite_volume.quantization_condition_2to2.Zeta00
z, zmu = Zeta00(), Zeta00(mu=1.0)
for der in [0, 1, 2]:
    assert abs(zmu(2.5, der) / z(2.5, der) - 1) < 1e-8
d2 = (z(2.5 + h, 1) - z(2.5 - h, 1)) / (2 * h)
assert abs(z(2.5, 2) / d2 - 1) < 1e-6

# iterate past non-existing states (n=7)
en = qcond2.get_energy(tandelta, n0=6)
qsq = [qcond2.q(next(en)) ** 2 for _ in range(2)]
assert 6 < qsq[0] < 8 and 8 < qsq[1] < 9
