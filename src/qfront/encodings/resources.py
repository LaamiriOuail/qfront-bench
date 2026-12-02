"""Logical circuit resources per encoding (protocol section 6, resources family). Counts follow the gate
decompositions used in encodings/states.py (decision); transpiled counts come only in Phase II.

E1   one RY per qubit                                   depth 1, no two-qubit gates
E2   RY then phase per qubit                            depth 2, no two-qubit gates
E2p  E2 layer, CNOT ring, E2 layer                      ring of n CNOTs (2 for n = 2, none for n = 1), applied in sequence
E3   real 2^n-amplitude preparation by uniformly controlled RY: level k (k = 0..n-1 controls) has 2^k RY and, for
     k >= 1, 2^k CNOT, all on one target: 2^n - 2 CNOTs, depth 1 + sum_k 2^(k+1) = 2^(n+1) - 3 (no optimisation)
E6   L = 3 layers of RY and a ring of n CNOTs (2 for n = 2), the ring applied in sequence
E5   L = 2 layers of H, RZ, then RZZ on a linear chain  each RZZ = CNOT-RZ-CNOT; a chain's n-1 RZZ fit in 2 parallel
                                                         rounds (even and odd edges), so a layer has depth 2 + 2*3
"""
from __future__ import annotations

from qfront.encodings.states import E6_LAYERS, n_qubits


def resources(encoding: str, R: int, layers: int = 2) -> dict:
    n = n_qubits(encoding, R)
    if encoding == "E1":
        return {"n_qubits": n, "two_qubit_gates": 0, "logical_depth": 1}
    if encoding == "E2":
        return {"n_qubits": n, "two_qubit_gates": 0, "logical_depth": 2}
    if encoding == "E2p":
        cnots = 0 if n == 1 else (2 if n == 2 else n)
        return {"n_qubits": n, "two_qubit_gates": cnots, "logical_depth": 2 + cnots + 2}
    if encoding == "E3":
        return {"n_qubits": n, "two_qubit_gates": 2**n - 2, "logical_depth": 2 ** (n + 1) - 3}
    if encoding == "E5":
        rounds = 0 if n == 1 else (1 if n == 2 else 2)
        return {"n_qubits": n, "two_qubit_gates": layers * 2 * (n - 1), "logical_depth": layers * (2 + 3 * rounds)}
    if encoding == "E6":
        ring = 0 if n == 1 else n
        return {"n_qubits": n, "two_qubit_gates": E6_LAYERS * ring, "logical_depth": E6_LAYERS * (1 + ring)}
    raise ValueError(encoding)
