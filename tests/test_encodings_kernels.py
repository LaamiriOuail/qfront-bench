"""Identity checks for layers L4-L5 (protocol sections 4.2-4.3 and 11, step 2)."""
import numpy as np
import pytest

from c1bench.encodings import states as st
from c1bench.kernels import quantum as qk
from c1bench.kernels import surrogates as sg

rng = np.random.default_rng(0)


def X(n, R):
    return rng.uniform(-1, 1, (n, R))


@pytest.mark.parametrize("enc", ["E1", "E2", "E2p", "E3", "E5"])
@pytest.mark.parametrize("R", [2, 4, 8])
def test_states_normalised_and_sized(enc, R):
    psi = st.encode(enc, X(7, R), 0.9)
    assert psi.shape == (7, 2 ** st.n_qubits(enc, R))
    assert np.allclose(np.linalg.norm(psi, axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("enc", ["E1", "E2", "E3"])
@pytest.mark.parametrize("R", [2, 4, 8])
@pytest.mark.parametrize("s", [0.05, np.pi / 4, 2.0])
def test_fqk_closed_form_matches_simulation(enc, R, s):
    A, B = X(6, R), X(5, R)
    sim = qk.fqk(st.encode(enc, A, s), st.encode(enc, B, s))
    assert np.allclose(sim, qk.fqk_closed(enc, A, B, s), atol=1e-8)


@pytest.mark.parametrize("enc", ["E1", "E2"])
@pytest.mark.parametrize("R", [2, 4, 8])
def test_pqk_closed_form_matches_simulation(enc, R):
    A, B, s, g = X(6, R), X(5, R), 0.8, 0.7
    sim = qk.pqk(st.encode(enc, A, s), st.encode(enc, B, s), g)
    assert np.allclose(sim, qk.pqk_closed(enc, A, B, s, g), atol=1e-8)


def _e5_by_gates(x, s, layers=2):
    """Independent gate-by-gate E5: H on all qubits, RZ(2 y_i), RZZ(2 (pi - y_i)(pi - y_j)) on the chain."""
    n = len(x)
    y = s * x
    Z = st._z_signs(n)
    psi = np.zeros(2**n, complex)
    psi[0] = 1
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    Hn = H
    for _ in range(n - 1):
        Hn = np.kron(Hn, H)
    for _ in range(layers):
        psi = Hn @ psi
        for i in range(n):                       # RZ(2 y_i) = exp(-i y_i Z_i)
            psi = np.exp(-1j * y[i] * Z[:, i]) * psi
        for i in range(n - 1):                   # RZZ(2 phi) = exp(-i phi Z_i Z_j)
            phi = (np.pi - y[i]) * (np.pi - y[i + 1])
            psi = np.exp(-1j * phi * Z[:, i] * Z[:, i + 1]) * psi
    return psi


@pytest.mark.parametrize("n", [2, 3, 5])
def test_e5_fast_transform_matches_gate_by_gate(n):
    x = rng.uniform(-1, 1, n)
    fast = st.encode("E5", x[None, :], 0.6)[0]
    slow = _e5_by_gates(x, 0.6)
    assert abs(abs(np.vdot(fast, slow)) - 1) < 1e-10   # equal up to a global phase


@pytest.mark.parametrize("n", [3, 4, 6])
def test_twin_metric_one_layer_equals_signless_laplacian(n):
    """Tekeli 2026 (LR151), Prop. 1: for one ZZ layer the metric is I + pi^2 Q."""
    G = sg.twin_metric("E5", n, state_fn=lambda Y: st.e5(Y, 1.0, layers=1))
    M = np.eye(n) + np.pi**2 * sg.signless_laplacian_chain(n)
    assert np.allclose(G, M, atol=1e-5)


def test_twin_matches_two_layer_kernel_at_small_bandwidth():
    """Prop. 3: 1 - K = s^2 u^T G u + O(s^3) for any depth."""
    n, s = 4, 1e-3
    A, B = X(5, n), X(5, n)
    G = sg.twin_metric("E5", n)
    K = qk.fqk(st.encode("E5", A, s), st.encode("E5", B, s))
    T = sg.twin(A, B, s, G)
    assert np.allclose(1 - K, 1 - T, rtol=1e-2, atol=1e-9)


def test_e2p_entangles_and_e2_does_not():
    Xs = X(3, 4)
    for enc, expect_product in [("E2", True), ("E2p", False)]:
        psi = st.encode(enc, Xs, 1.1)
        purities = np.einsum("nqab,nqba->nq", qk.rdm1(psi), qk.rdm1(psi)).real
        assert np.allclose(purities, 1.0) == expect_product


def test_kernels_symmetric_unit_diagonal():
    A = X(6, 4)
    for enc in ["E2p", "E5"]:
        psi = st.encode(enc, A, 0.8)
        for K in (qk.fqk(psi, psi), qk.pqk(psi, psi, 0.5)):
            assert np.allclose(K, K.T) and np.allclose(np.diag(K), 1.0)
