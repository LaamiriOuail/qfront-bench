"""Logical circuit resources per encoding (protocol section 6, resources family). Counts follow the gate
decompositions used in encodings/states.py (decision); transpiled counts come only in Phase II.

E1   one RY per qubit                                   depth 1, no two-qubit gates
E2   RY then phase per qubit                            depth 2, no two-qubit gates
E2p  E2 layer, CNOT ring, E2 layer                      ring of n CNOTs (2 for n = 2, none for n = 1), applied in sequence
E3   amplitude state preparation                        generic preparation; not decomposed here (None)
E5   L = 2 layers of H, RZ, then RZZ on a linear chain  each RZZ = CNOT-RZ-CNOT; a chain's n-1 RZZ fit in 2 parallel
                                                         rounds (even and odd edges), so a layer has depth 2 + 2*3
"""
from __future__ import annotations

from qfront.encodings.states import n_qubits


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
        return {"n_qubits": n, "two_qubit_gates": None, "logical_depth": None}
    if encoding == "E5":
        rounds = 0 if n == 1 else (1 if n == 2 else 2)
        return {"n_qubits": n, "two_qubit_gates": layers * 2 * (n - 1), "logical_depth": layers * (2 + 3 * rounds)}
    raise ValueError(encoding)
