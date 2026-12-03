#################################################################################
#
# error.py: definition and properties of the error classes and functions
# Copyright (C) 2020-2025 Mattia Bruno
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 2
# of the License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, write to the Free Software
# Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
#
#################################################################################


import numpy
from scipy import special
import pyobs

from pyobs.misc import plt


def find_closest(arr, x0):
    return (numpy.abs(numpy.array(arr) - x0)).argmin()


def multiplicity(xmax, lat=None):
    """
    Number of Gamma terms entering the summed autocorrelation function for every
    value of the index `w = 0, ..., xmax-1`.
    For Monte Carlo chains `w` is the lag `t` and the folded sum over `[-W, W]`
    contains `t=0` once and `t>0` twice. For master-field data `w` is the squared
    radius `r^2` and the multiplicity is the number of lattice points in the shell
    `|x|^2 = r^2` (minimal image convention).
    """
    if lat is None:
        m = 2.0 * numpy.ones(xmax)
        m[0] = 1.0
        return m
    return pyobs.core.mftools.intrsq(
        numpy.ones(numpy.prod(lat)), pyobs.int_array(lat), xmax
    )


class variance:
    def __init__(self, n, g, Stau, D, k, mult, fold=False):
        self.D = D
        self.k = k
        self.Stau = Stau
        z = (D) * 0.5
        self.OmegaD = numpy.pi ** (z) / special.gamma(z) * 2

        (s, xmax) = numpy.shape(g)
        # rows with g[:,0] == 0 have no fluctuations (e.g. vanishing imaginary part)
        g0 = numpy.where(g[:, 0] != 0.0, g[:, 0], 1.0)
        mask = numpy.sum(abs(g / g0[:, None]), axis=0) > 1e-15
        mask[0] = True
        idx = numpy.arange(len(mask))[mask]
        self.x = [i for i in (idx if fold else numpy.sqrt(idx))]
        # number of Gamma terms summed in cvar up to (and including) each
        # element of self.x; only indices with data contribute, i.e. 2W+1 in 1D
        # without holes in the MC history
        self.npts = numpy.cumsum(numpy.asarray(mult)[idx])

        gg = g[:, idx] / n[:, idx]

        if fold:
            _gg = numpy.array(gg)
            _gg[:, 1:] *= 2.0
            self.cvar = numpy.cumsum(_gg, axis=1)
        else:
            self.cvar = numpy.cumsum(gg, axis=1)
        self.N = n[:, 0]
        self.xopt = [self.x[-1]] * self.size
        self.var = pyobs.double_array((self.size, 2), zeros=True)

    def g(self, i, a):
        cov = self.cvar[a, i] / self.cvar[a, 0]
        if abs(cov - 1.0) < 1e-15:
            return -1
        j = self.D - self.k
        xi = float(self.x[i])

        am = (special.gamma(j) * self.OmegaD / cov) ** (1.0 / j) / float(self.Stau)
        h = -numpy.exp(-am * xi) * xi ** (j - 1) * am ** (j) / special.gamma(j)
        return h + numpy.sqrt(
            self.D * self.OmegaD * 0.5 / self.N[a] * xi ** (self.D - 2)
        )

    def find_opt(self):
        for a in range(self.size):
            if self.cvar[a, 0] == 0.0:
                i = 0
            else:
                i = 0
                for i in range(1, len(self.x)):
                    if self.g(i, a) > 0:
                        break
                while self.cvar[a, i] < self.cvar[a, 0]:
                    i -= 1
            if self.cvar[a, i] < 0:
                i = 0
                print(f"Warning: automatic window failed for obs {a}, using {i}")

            self.xopt[a] = self.x[i]
            self.var[a, 0] = self.cvar[a, i]
            self.var[a, 1] = self.cvar[a, i] * self.stat_relerr(i, a)

            if (self.cvar[a, 0] != 0.0) and (
                self.xopt[a] == self.x[-1]
            ):  # pragma: no cover
                print(
                    f"Warning: automatic window failed for obs {a}, using {self.xopt[a]}"
                )

    def set_opt(self, xopt):
        for a in range(self.size):
            if isinstance(xopt, (list, numpy.ndarray)):
                if xopt[a] in self.x:
                    i = self.x.index(xopt[a])
                else:
                    i = find_closest(self.x, xopt[a])
            else:
                if xopt in self.x:
                    i = self.x.index(xopt)
                else:
                    i = find_closest(self.x, xopt)

            self.xopt[a] = self.x[i]
            self.var[a, 0] = self.cvar[a, i]
            self.var[a, 1] = numpy.abs(self.cvar[a, i]) * self.stat_relerr(i, a)

    def stat_relerr(self, i, a):
        # Wolff: (d sigma^2 / sigma^2)^2 = 2 (2W+1) / N, generalized to
        # 2 n / N with n the number of Gamma terms summed in the window;
        # asymptotically n(r) -> Omega_D r^D / D. `i` is a position (or slice) in self.x
        return numpy.sqrt(2.0 * self.npts[i] / self.N[a])

    def correct_gamma_bias(self):
        for a in range(self.size):
            # Wolff: Gamma(t) -> Gamma(t) + C/N for every term in the folded sum,
            # i.e. C_F(W) -> C_F(W) + (2W+1) C/N without holes in the MC history
            self.cvar[a, :] += self.npts * self.var[a, 0] / self.N[a]
        self.set_opt(self.xopt)

    def tauint(self):
        tau = pyobs.double_array((self.full_size, 2), zeros=True)
        for a in self.mask:
            i = self.mask.index(a)
            if self.cvar[i, 0] > 0.0:
                tau[a, 0] = self.var[i, 0] / self.cvar[i, 0]
                tau[a, 1] = self.var[i, 1] / self.cvar[i, 0]
        return tau

    def sigma(self):
        out0 = pyobs.double_array((self.full_size,), zeros=True)
        out1 = pyobs.double_array((self.full_size,), zeros=True)
        for a in self.mask:
            i = self.mask.index(a)
            out0[a] = self.var[i, 0] / self.N[i]
            out1[a] = self.var[i, 1] / self.N[i]
        return [out0, out1]

    def plot(self, xlab, desc, ed, pfile):
        for a in range(self.size):
            plt.figure()
            plt.title(f"{desc}; {ed}; {a}")
            plt.xlabel(xlab)
            plt.ylabel("covariance")

            y = self.cvar[a, :] / self.cvar[a, 0]
            err = self.stat_relerr(slice(None), a)

            plt.plot(self.x, y, ".-", color="C0")
            plt.fill_between(
                self.x, y * (1.0 + err), y * (1.0 - err), alpha=0.3, color="C0"
            )
            plt.plot([0, self.x[-1]], [0, 0], "-k", lw=0.75)
            plt.plot(
                [self.xopt[a]] * 2,
                [0, self.var[a, 0] / self.cvar[a, 0]],
                "-",
                color="C1",
                label=f"opt={self.xopt[a]}",
            )
            plt.xlim(0, self.xopt[a] * 2)
            dy = self.var[a, 1] / self.cvar[a, 0]
            plt.ylim(1 - dy * 2, self.var[a, 0] / self.cvar[a, 0] + dy * 3)
            plt.legend(loc="upper right")
            plt.show()

    def cum_var(self):
        dy = numpy.array(self.cvar)
        for a in range(self.size):
            dy[a, :] *= self.stat_relerr(slice(None), a)
        return [self.x, self.cvar, dy]


def plot_piechart(desc, errs, tot):
    n = numpy.reciprocal(tot)
    s = numpy.size(tot)
    x = []
    for v in errs.values():
        x.append(numpy.reshape(v * n, (s,)))
    x = numpy.array(x)
    for a in range(s):
        plt.figure()
        plt.title(f"{desc}; {a}")
        plt.pie(x[:, a], labels=errs.keys(), autopct="%.0f%%", radius=1.0)
        plt.axis("equal")
        plt.show()


def init_var(x, name):
    keys = []
    ismf = False
    for rn in x.delta:
        if rn.split(":")[0] == name:
            keys.append(rn)
            if not x.delta[rn].lat is None:
                ismf = True
    if ismf:
        lat = x.delta[keys[0]].lat
        for ik in keys:
            if numpy.any(x.delta[ik].lat != lat):  # pragma: no cover
                raise pyobs.PyobsError(
                    "Lattice does not match among different replicas of same ensemble"
                )
        xmax = x.delta[
            keys[0]
        ].rrmax()  # int(min([x.mfdata[kk].rrmax() for kk in keys]))
        rescale = [1] * len(keys)
    else:
        rescale = pyobs.int_array((len(keys),), zeros=True)
        wmax = pyobs.int_array((len(keys),), zeros=True)
        for ik in range(len(keys)):
            d = x.delta[keys[ik]]
            rescale[ik] = numpy.min(numpy.diff(d.idx))
            wmax[ik] = d.wmax() * rescale[ik]
        gcd = numpy.gcd.reduce(rescale)  # greatest common divisor
        rescale = rescale // gcd
        xmax = min(wmax) // gcd
        del wmax

    mult = multiplicity(xmax, x.delta[keys[0]].lat if ismf else None)
    return [keys, ismf, xmax, rescale, mult]


class var(variance):
    def __init__(self, x, name, Stau, k):
        [keys, self.ismf, xmax, rescale, mult] = init_var(x, name)

        # union of masks from replicas
        mask = []
        for ik in keys:
            mask += x.delta[ik].mask
        self.mask = list(set(mask))
        self.size = len(self.mask)

        n = pyobs.double_array((self.size, xmax), zeros=True)
        g = pyobs.double_array((self.size, xmax), zeros=True)

        # with this code we cover the situation where 1 obs happens to be known on 1 replica
        # and another obs in another replica, which may have different dtrj
        for i in range(len(keys)):
            d = x.delta[keys[i]]
            _xmax = xmax // rescale[i]
            for j in range(d.size):
                a = self.mask.index(d.mask[j])
                res = d.gamma(_xmax, j)
                n[a, :: rescale[i]] += res[0]
                g[a, :: rescale[i]] += res[1]

        if self.ismf:
            D = len(x.delta[keys[0]].lat)
            variance.__init__(self, n, g, Stau, D, k, mult)
        else:
            variance.__init__(self, n, g, Stau, 1, k, mult, fold=True)
        self.full_size = x.size


class covar(variance):
    def __init__(self, x, name):
        [keys, self.ismf, xmax, rescale, mult] = init_var(x, name)

        # union of masks from replicas
        mask = []
        for ik in keys:
            mask += x.delta[ik].mask
        self.mask = list(set(mask))
        self.size = len(self.mask)
        self.size *= self.size + 1
        self.size //= 2

        n = pyobs.double_array((self.size, xmax), zeros=True)
        g = pyobs.double_array((self.size, xmax), zeros=True)

        # with this code we cover the situation where 1 obs happens to be known on 1 replica
        # and another obs in another replica, which may have different dtrj
        for i in range(len(keys)):
            d = x.delta[keys[i]]
            _xmax = xmax // rescale[i]
            for u in range(d.size):
                a = self.mask.index(d.mask[u])
                for v in range(u, d.size):
                    b = self.mask.index(d.mask[v])
                    res = d.gamma(_xmax, u, v)

                    j = b + a * (len(self.mask) - 1) - a * (a - 1) // 2
                    n[j, :: rescale[i]] += res[0]
                    g[j, :: rescale[i]] += res[1]

        # Stau and k passed but not utilized
        Stau = 1.5
        k = 1
        if self.ismf:
            D = len(x.delta[keys[0]].lat)
            variance.__init__(self, n, g, Stau, D, k, mult)
        else:
            variance.__init__(self, n, g, Stau, 1, k, mult, fold=True)
        self.full_size = x.size

    def covar(self):
        out0 = pyobs.double_array((self.full_size, self.full_size), zeros=True)
        out1 = pyobs.double_array((self.full_size, self.full_size), zeros=True)
        c = 0
        for a in self.mask:
            for b in self.mask[self.mask.index(a) :]:
                out0[a, b] = self.var[c, 0] / self.N[c]
                out1[a, b] = self.var[c, 1] / self.N[c]

                out0[b, a] = out0[a, b]
                out1[b, a] = out1[a, b]
                c += 1
        return [out0, out1]


class errinfo:
    def __init__(self, Stau=1.5, k=0, W=None, gamma_bias=True):
        self.Stau = Stau
        self.k = k
        self.W = W
        self.gamma_bias = gamma_bias


def gamma_error(x, name, plot=False, pfile=None, einfo=None):
    if einfo is None:
        einfo = errinfo()

    v = var(x, name, einfo.Stau, einfo.k)
    if einfo.W is None:
        v.find_opt()
    else:
        v.set_opt(einfo.W)

    if not v.ismf:
        if einfo.gamma_bias:
            v.correct_gamma_bias()
        tau = v.tauint() * 0.5
    else:
        tau = v.tauint()

    if plot:  # pragma: no cover
        v.plot("|R|/a" if v.ismf else "icnfg", x.description, name, pfile)
    return v.sigma() + [tau] + v.cum_var()


def covariance(x, name, W):
    cov = covar(x, name)
    cov.set_opt(W)

    if not cov.ismf:
        cov.correct_gamma_bias()

    return cov.covar()
