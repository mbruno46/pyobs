#################################################################################
#
# interpolation.py: interpolate a set of data points as observables
# Copyright (C) 2021 Mattia Bruno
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
import pyobs

__all__ = ["interpolate", "trapezoid"]


class interpolate:
    """
    Finds the polynomial with maximal degree passing exactly
    through the points given by `x` and `y`.

    Parameters:
       x (array): x coordinates of the points
       y (observable): y coordinates of the points

    When called on an array or float or observable, it evaluates
    the polynomial at the locations specified by the input parameters.

    Examples:
       >>> int0 = pyobs.interpolate(xax[0:5], yobs[0:5]) # interpolations with different degrees
       >>> int1 = pyobs.interpolate(xax[0:4], yobs[0:4])
       >>> int0([0.2, 0.3]) # evalutes the polynomial at those values
    """

    def __init__(self, x, y):
        """ """
        N = len(x)
        pyobs.assertion(
            len(y.shape) == 1,
            f"Unexpected observable with shape ${x.shape}; only vectors are supported",
        )
        pyobs.assertion(
            y.size == N,
            f"Unexpected observable with shape ${x.shape} not matching size of x",
        )
        M = pyobs.double_array([[x[i] ** k for k in range(N)] for i in range(N)])
        w = numpy.linalg.eig(M)[0]
        pyobs.assertion(
            abs(max(w) / min(w)) < 1e16,
            f"Singular matrix; decrease number of points from {N}",
        )
        Minv = numpy.linalg.inv(M)
        mean = Minv @ y.mean
        g = pyobs.gradient(lambda x: Minv @ x, y.mean)
        self.coeff = pyobs.derobs([y], mean, [g])
        self.k = N

    def __call__(self, x):
        """
        Evaluates the polynomial at the locations `x`.

        Parameters:
           x (array or float): location where the interpolated
               function should be evaluated

        Returns:
           observable: the evaluated function at `x`.
        """
        if type(x) is pyobs.observable:
            pyobs.assertion(
                len(x.shape) == 1,
                f"Unexpected observable with shape ${x.shape}; only vectors supported",
            )
            N = x.shape[0]
        else:
            N = len(x)
            x = pyobs.double_array(x)
        res = pyobs.repeat(self.coeff[0], N)
        for i in range(1, self.k):
            res += pyobs.repeat(self.coeff[i], N) * (x**i)
        return res

    def solve(self, target, bracket):
        """
        Finds the location `x` where the polynomials equals a certain target value.
        """

        def f(x, a):
            return numpy.sum([a[i] * x**i for i in range(self.k)]) - target

        def dfx(x, a):
            return numpy.sum([i * a[i] * x ** (i - 1) for i in range(1, self.k)])

        def dfa(x, a):
            return [x**i for i in range(self.k)]

        return pyobs.optimize.root_scalar(self.coeff, f, dfx, dfa, bracket=bracket)


def trapezoid(y, x):
    """
    Integrates `y(x)` with the composite trapezoidal rule.

    Parameters:
       y (observable or array): values of the integrand, one-dimensional,
          with the same length as `x`
       x (array or observable): integration points (not necessarily equally
          spaced), one-dimensional

    Returns:
       observable or float: the integral
       :math:`\\sum_{i=0}^{N-2} \\frac{1}{2} (y_{i+1}+y_i)(x_{i+1}-x_i)`.
       It is an observable if either `y` or `x` is an observable.

    Notes:
       The error from the discretization of the integral is not included.

    Examples:
       >>> x = numpy.linspace(0, 1, 11)
       >>> I = pyobs.optimize.trapezoid(yobs, x)
       >>> print(I)
    """
    pyobs.assertion(
        len(x.shape) == 1,
        f"Unexpected x-axis with shape {x.shape}; only vectors supported",
    )
    pyobs.assertion(
        y.shape == x.shape,
        f"Shapes of y {y.shape} and x {x.shape} do not match",
    )
    dx = x[1:] - x[:-1]
    s = 0.5 * (y[1:] + y[:-1]) * dx
    if isinstance(s, pyobs.observable):
        return pyobs.sum(s)
    return numpy.sum(s)
