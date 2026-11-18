"""Independent check of the simulated encodings against PennyLane's statevector simulator (optional extra 'checks')."""
import numpy as np
import pytest

qml = pytest.importorskip("pennylane")

from c1bench.encodings import states as st

rng = np.random.default_rng(1)


def _pl_state(build, n):
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circ():
        build()
        return qml.state()

    return np.asarray(circ())


@pytest.mark.parametrize("n", [2, 3, 4])
def test_e5_matches_pennylane(n):
    x, s = rng.uniform(-1, 1, n), 0.7
    y = s * x

    def build():
        for _ in range(2):
            for i in range(n):
                qml.Hadamard(i)
            for i in range(n):
                qml.RZ(2 * y[i], wires=i)                       # exp(-i y Z)
            for i in range(n - 1):
                qml.IsingZZ(2 * (np.pi - y[i]) * (np.pi - y[i + 1]), wires=[i, i + 1])   # exp(-i phi ZZ)

    ref = _pl_state(build, n)
    ours = st.encode("E5", x[None, :], s)[0]
    assert abs(abs(np.vdot(ref, ours)) - 1) < 1e-10


@pytest.mark.parametrize("R", [4, 6, 8])
def test_e2p_matches_pennylane(R):
    x, s = rng.uniform(-1, 1, R), 0.9
    n = R // 2

    def layer():
        for j in range(n):
            qml.RY(2 * s * x[2 * j], wires=j)
            qml.PhaseShift(2 * s * x[2 * j + 1], wires=j)

    def build():
        layer()
        pairs = [(0, 1), (1, 0)] if n == 2 else [(j, (j + 1) % n) for j in range(n)]
        for c, t in pairs:
            qml.CNOT(wires=[c, t])
        layer()

    ref = _pl_state(build, n)
    ours = st.encode("E2p", x[None, :], s)[0]
    assert abs(abs(np.vdot(ref, ours)) - 1) < 1e-10
