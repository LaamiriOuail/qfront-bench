"""Extension protocol X3: exact MPS states and kernels equal the statevector ones; bond dimension <= Proposition 3."""
import numpy as np
import pytest

from qfront.encodings.states import encode, n_qubits
from qfront.kernels import mps
from qfront.kernels import quantum as qk


@pytest.mark.parametrize("enc,R", [("E1", 8), ("E2", 8), ("E2p", 4), ("E2p", 16), ("E5", 2), ("E5", 8),
                                   ("E6", 4), ("E6", 12)])
def test_mps_matches_statevector(enc, R):
    X = np.random.default_rng(R).uniform(-1.3, 1.3, (5, R))      # outside [-1, 1] too, as validation rows can be
    s = 0.8
    sv, M = encode(enc, X, s), mps.encode_mps(enc, X, s)
    assert max(np.abs(m.dense() - v).max() for m, v in zip(M, sv)) < 1e-10
    assert np.abs(mps.fqk_mps(M, M) - qk.fqk(sv, sv)).max() < 1e-10
    assert np.abs(mps.rdm1_mps(M) - qk.rdm1(sv)).max() < 1e-10


@pytest.mark.parametrize("enc,R", [("E2p", 64), ("E5", 32), ("E6", 32)])
def test_bond_dimension_bound(enc, R):
    X = np.random.default_rng(0).uniform(-1, 1, (2, R))
    M = mps.encode_mps(enc, X, 1.1)
    assert all(m.n == n_qubits(enc, R) for m in M)
    assert max(m.max_bond for m in M) <= mps.BOUND[enc]
