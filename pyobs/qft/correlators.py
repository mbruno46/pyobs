#################################################################################
#
# correlators.py: construct correlators from single operators
# Copyright (C) 2025 Mattia Bruno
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

import numpy as np
import pyobs


def two_point_correlator(op1, op2, axis=0, sources=False, separations=None):
    """
    Builds the two-point correlator of the fluctuations of two operators,
    measured on the same configurations of a single ensemble,
    `C(t) = < dO1(x+t) dO2(x)^* >` with `dO = O - <O>` and periodic
    boundary conditions along `axis`.

    Parameters:
       op1 (obs): first operator, e.g. with shape `(T,)` or `(T, ...)`
       op2 (obs): second operator, same shape and ensemble as `op1`
       axis (int, optional): axis of the separation `t`; default 0
       sources (bool, optional): if False (default) the correlator is averaged
          over the position `x`; if True the position is kept
       separations (list, optional): separations `t` used when `sources` is True;
          default all

    Returns:
       obs: the correlator, with the same shape as the operators if `sources`
       is False, otherwise with shape `(len(separations),) + op1.shape`, where
       the second index `y` is the position of `op1`, i.e. `dO1(y) dO2(y-t)`.
       The correlator is real if both operators are real.

    Examples:
       >>> corr = pyobs.qft.correlators.two_point_correlator(op1, op2)
       >>> corr_src = pyobs.qft.correlators.two_point_correlator(op1, op2, sources=True)
    """
    for op in [op1, op2]:
        pyobs.assertion(
            len(op.ename) == 1,
            f"Operators should be measured on a single ensemble; found {op.ename}",
        )
    pyobs.assertion(
        op1.ename == op2.ename,
        f"Ensembles of operators do not match: {op1.ename} vs {op2.ename}",
    )
    pyobs.assertion(
        op1.shape == op2.shape,
        f"Shapes of operators do not match: {op1.shape} vs {op2.shape}",
    )
    is_real = not (np.iscomplexobj(op1.mean) or np.iscomplexobj(op2.mean))

    k1 = pyobs.get_keys(op1, op1.ename[0])
    k2 = pyobs.get_keys(op2, op2.ename[0])

    corr = pyobs.observable()

    for key in set(k1).intersection(k2):
        pyobs.assertion(
            op1.delta[key].idx == op2.delta[key].idx,
            f"Operators measured on different configurations in replica {key}",
        )

        if sources:
            seps = range(op1.shape[axis]) if separations is None else separations
            d = []
            for op in [op1, op2]:
                d += [op.delta[key].delta.T.reshape((op.delta[key].n,) + op.shape)]

            aux = np.zeros(
                (
                    d[0].shape[0],
                    len(seps),
                )
                + op1.shape,
                dtype=np.result_type(d[0], d[1]),
            )
            for i, dt in enumerate(seps):
                aux[:, i] = d[0] * np.roll(np.conj(d[1]), dt, axis=axis + 1)

            corr.create(
                key.split(":")[0],
                np.array(aux).flatten(),
                rname=key.split(":")[1],
                shape=(len(seps),) + op1.shape,
            )
        else:
            aux = []
            for op in [op1, op2]:
                d = op.delta[key].delta.T.reshape((op.delta[key].n,) + op.shape)
                aux += [np.fft.fftn(d, axes=[axis + 1])]

            tmp = (
                np.fft.ifftn(aux[0] * np.conj(aux[1]), axes=[axis + 1])
                / op1.shape[axis]
            )
            if is_real:
                tmp = tmp.real
            corr.create(
                key.split(":")[0],
                tmp.flatten(),
                rname=key.split(":")[1],
                shape=op1.shape,
            )

    return corr
