"""QAOA graph coloring — N nodes x K colors, one-hot binary variables.

Encoding (Lucas 2014, sec. 6.1): qubit v*K + i <=> "node v has color i".
QUBO = A * sum_v (1 - sum_i x_vi)^2      (each node exactly one color)
     + A * sum_(u,v in E) sum_i x_ui*x_vi (adjacent nodes differ)
A valid K-coloring has QUBO cost exactly 0.

Runs as a VQA job: the QUBO is mapped to a {Z, ZZ} Ising observable
(x = (1 - Z)/2) and vortex-compute's QAOA ansatz evolves under that same
cost Hamiltonian (Lightning lane, multi-start — the DEFER-AWF-B path).

Inputs (all optional — `{}` runs the 4-node ring x 3 colors = 12-qubit demo):
  - edges:      list of [u, v] pairs (default: 4-node ring; N*K <= 24 qubits)
  - num_colors: K >= 2                (default: 3)
  - num_layers: QAOA depth p, 1..6    (default: 2)

Sandbox: no imports — pure dict/list logic only.
"""

_DEMO_EDGES = [[0, 1], [1, 2], [2, 3], [3, 0]]

# Guards: build()/interpret() run inline in vortex-job's event loop (no
# timeout), and num_qubits = n*k feeds a statevector VQA lane — cap both
# BEFORE the O(n*k^2) QUBO loops.
_MAX_QUBITS = 24    # n * k; demo is 12
_MAX_EDGES = 2048


def _fail(message):
    """Abort with a descriptive server-side log line. The sandbox exposes
    no exception classes, so raise via a KeyError carrying the message
    (executor logs it; the API returns its generic failure envelope)."""
    return {}[message]


def _clean_edges(raw):
    edges = []
    if isinstance(raw, list):
        for e in raw:
            if (
                isinstance(e, (list, tuple)) and len(e) == 2
                and isinstance(e[0], int) and isinstance(e[1], int)
                and e[0] >= 0 and e[1] >= 0 and e[0] != e[1]
            ):
                edges.append([e[0], e[1]])
    return edges if edges else [list(e) for e in _DEMO_EDGES]


def _problem(input_data):
    """Resolve (edges, num_nodes, num_colors, qubo, offset) from inputs."""
    edges = _clean_edges(input_data.get("edges"))
    k = input_data.get("num_colors", 3)
    if not isinstance(k, int) or k < 2 or k > 8:
        k = 3
    n = 0
    for a, b in edges:
        n = max(n, a + 1, b + 1)
    if len(edges) > _MAX_EDGES:
        _fail(f"graph-coloring: {len(edges)} edges exceeds the {_MAX_EDGES}-edge limit")
    if n * k > _MAX_QUBITS:
        _fail(f"graph-coloring: {n} nodes x {k} colors needs {n * k} qubits; "
              f"max supported is {_MAX_QUBITS} (the VQA lane simulates a full "
              f"statevector)")

    a_pen = 1.0  # penalty weight — pure feasibility problem, any A > 0 works
    qubo = {}   # {(p, q): coeff} with p <= q; qubit index = node*k + color
    const = 0.0
    for v in range(n):
        const += a_pen  # the "+1" from (1 - sum x)^2
        for i in range(k):
            pi = v * k + i
            qubo[(pi, pi)] = qubo.get((pi, pi), 0.0) - a_pen  # x^2 - 2x = -x
            for j2 in range(i + 1, k):
                pj = v * k + j2
                qubo[(pi, pj)] = qubo.get((pi, pj), 0.0) + 2.0 * a_pen
    for u, v in edges:
        for i in range(k):
            pu, pv = u * k + i, v * k + i
            key = (pu, pv) if pu < pv else (pv, pu)
            qubo[key] = qubo.get(key, 0.0) + a_pen
    return edges, n, k, qubo, const


def _qubo_to_ising(qubo, const):
    """Map QUBO (x in {0,1}) to Ising Z terms via x = (1 - Z)/2."""
    h, jj, offset = {}, {}, const
    for (a, b), q in qubo.items():
        if a == b:
            offset += q / 2.0
            h[a] = h.get(a, 0.0) - q / 2.0
        else:
            offset += q / 4.0
            h[a] = h.get(a, 0.0) - q / 4.0
            h[b] = h.get(b, 0.0) - q / 4.0
            jj[(a, b)] = jj.get((a, b), 0.0) + q / 4.0
    terms = [
        {"pauli": "Z", "qubits": [i], "coefficient": h[i]}
        for i in sorted(h) if abs(h[i]) > 1e-12
    ] + [
        {"pauli": "ZZ", "qubits": [a, b], "coefficient": jj[(a, b)]}
        for a, b in sorted(jj) if abs(jj[(a, b)]) > 1e-12
    ]
    return terms, offset


class AlgorithmTemplate:

    def build(self, input_data, ctx):
        edges, n, k, qubo, const = _problem(input_data)
        terms, _offset = _qubo_to_ising(qubo, const)
        p = input_data.get("num_layers", 2)
        if not isinstance(p, int) or p < 1 or p > 6:
            p = 2
        params = []
        for layer in range(p):
            params.append(f"gamma_{layer}")
            params.append(f"beta_{layer}")
        backend = ctx.get("backend_id", "auto") if isinstance(ctx, dict) else "auto"
        return {
            "type": "vqa",
            "backend_id": backend if backend != "auto" else "openqc-noiseless",
            "provider": "openqc",
            "vqa_config": {
                "ansatz_type": "qaoa",
                "num_qubits": n * k,
                "parameters": params,
                "initial_params": [0.1] * (2 * p),
                "observable": {"type": "hamiltonian", "terms": terms},
                "optimizer": "ADAM",       # gradient lane -> problem-specific QAOA ansatz
                "num_starts": 3,           # non-convex landscape: keep best of 3 restarts
                "max_iterations": 150,
                "shots_per_iteration": 2048,
            },
        }

    def interpret(self, raw_result, input_data):
        edges, n, k, qubo, const = _problem(input_data)
        _terms, offset = _qubo_to_ising(qubo, const)

        # Sampled path (counts present): decode the best sampled coloring.
        counts = raw_result.get("counts") or {}
        if counts:
            best_state, best_cost, best_cnt = None, None, 0
            for state, cnt in counts.items():
                s = state.replace(" ", "")
                bits = [0] * (n * k)
                for q in range(min(n * k, len(s))):
                    bits[q] = int(s[len(s) - 1 - q])
                cost = const
                for (a, b), coeff in qubo.items():
                    cost += coeff * bits[a] * (bits[b] if b != a else 1)
                if best_cost is None or cost < best_cost or (cost == best_cost and cnt > best_cnt):
                    best_state, best_cost, best_cnt = state, cost, cnt
            s = best_state.replace(" ", "")
            assignment, one_hot_violations = {}, []
            for v in range(n):
                colors = [i for i in range(k) if v * k + i < len(s) and s[len(s) - 1 - (v * k + i)] == "1"]
                assignment[str(v)] = colors[0] if len(colors) == 1 else None
                if len(colors) != 1:
                    one_hot_violations.append(v)
            conflicts = [
                [u, v] for u, v in edges
                if assignment[str(u)] is not None and assignment[str(u)] == assignment[str(v)]
            ]
            return {
                "assignment": assignment,
                "valid_coloring": len(one_hot_violations) == 0 and len(conflicts) == 0,
                "one_hot_violations": one_hot_violations,
                "conflict_edges": conflicts,
                "sampled_penalty": round(best_cost, 6),
                "num_nodes": n,
                "num_colors": k,
            }

        # VQA path: only the optimized expectation value is available — no
        # sample to decode, so report the cost honestly and say so.
        vr = raw_result.get("vqa_result") or raw_result
        cost = vr.get("optimal_cost")
        out = {
            "num_nodes": n,
            "num_colors": k,
            "optimal_cost": cost,
            "total_iterations": vr.get("total_iterations", 0),
            "converged": vr.get("converged"),
            "optimal_params": vr.get("optimal_params"),
            "note": (
                "expected_penalty is the optimized QAOA expectation of the "
                "coloring-penalty Hamiltonian (0 = perfect valid coloring in "
                "expectation). The VQA result carries no measurement sample, "
                "so no explicit color assignment can be decoded here."
            ),
        }
        if isinstance(cost, (int, float)):
            out["expected_penalty"] = round(cost + offset, 6)
        return out
