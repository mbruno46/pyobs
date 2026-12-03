#################################################################################
#
# special.py: definitions of special functions for observables
# Copyright (C) 2020-2023 Mattia Bruno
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
import scipy
import pyobs

__all__ = [
    "besselk",
    "abs",
    "real",
    "imag",
]


def besselk(v, x):
    """
    Modified Bessel function of the second kind of real order `v`, element-wise.

    Parameters:
       v (float): order of the Bessel function
       x (obs): real observable where to evaluate the Bessel function

    Returns:
       obs : the modified bessel function computed for the input observable
    """
    new_mean = scipy.special.kv(v, x.mean)
    aux = scipy.special.kv(v - 1, x.mean) + scipy.special.kv(v + 1, x.mean)
    g = pyobs.gradient(lambda x: -0.5 * aux * x, x.mean, gtype="diag")
    return pyobs.derobs(
        [x], new_mean, [g], description=f"BesselK[{v}] of {x.description}"
    )


def abs(x):
    """
    Absolute value, element-wise; for complex observables
    :math:`|z| = \\sqrt{\\mathrm{Re}(z)^2 + \\mathrm{Im}(z)^2}`.

    Parameters:
       x (obs): input observable

    Returns:
       obs : the absolute value of the input observable, element-wise.

    Examples:
       >>> y = pyobs.abs(x)
       >>> y = abs(x)  # equivalent
    """
    if numpy.iscomplexobj(x.mean):
        re, im = real(x), imag(x)
        return pyobs.sqrt(re * re + im * im)
    g = pyobs.gradient(lambda y: numpy.sign(x.mean) * y, x.mean, gtype="diag")
    return pyobs.derobs([x], numpy.abs(x.mean), [g])


def real(x):
    """
    Real part of the observable, element-wise (as `numpy.real`).

    Parameters:
       x (obs): input observable

    Returns:
       obs : the real part of the input observable.

    Examples:
       >>> y = pyobs.real(x)
    """
    return pyobs.observable(x, projector=lambda v: v.real)


def imag(x):
    """
    Imaginary part of the observable, element-wise (as `numpy.imag`).

    Parameters:
       x (obs): input observable

    Returns:
       obs : the imaginary part of the input observable.

    Examples:
       >>> y = pyobs.imag(x)
    """
    return pyobs.observable(x, projector=lambda v: v.imag)
