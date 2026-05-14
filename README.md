# QAOA - Graph Coloring

> Solve graph coloring using QAOA with QUBO penalty encoding. N nodes with K colors use N*K binary variables. One-hot constraint per node (exactly one color) plus penalty for same-color adjacent nodes. Practical for 4 nodes x 3 colors (12 qubits).

## At a glance

| | |
|---|---|
| Slug | `qaoa-graph-coloring` |
| Qubits | 12 |
| Industries | logistics |
| Techniques | qaoa |
| Difficulty | intermediate |
| Computation model | gate |
| Access | `open` |
| License | Apache-2.0 |

## Circuit

_Coming soon — runnable implementation pending._

## How to run

### Python SDK

```python
from openqc import OpenQC

qc = OpenQC(api_key="oqc_...")           # see openqc.io → Settings → API Keys
result = qc.algorithm.run("qaoa-graph-coloring", input_data={})
print(result)
```

`input_data` is required (use `{}` if the algorithm takes no parameters).
`run()` polls until the job completes; pass `wait=False` to return the job id immediately.

### HTTP API

```bash
curl -X POST https://openqc.io/v1/jobs/algorithms/qaoa-graph-coloring/run \
  -H "Authorization: Bearer $OPENQC_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"input_data": {}, "backend": "auto"}'
```

Returns a job id; poll `GET /v1/jobs/{job_id}` until `status=completed`.

### CLI

A dedicated `openqc algorithm run ...` command is on the roadmap (Phase 9). Until then, use the SDK or HTTP examples above.

## References

- https://doi.org/10.3389/fphy.2014.00005

---
Maintained by the OpenQC team. See [CONTRIBUTING.md](https://github.com/openqc-io/algorithms-index/blob/main/CONTRIBUTING.md) for how to propose changes.
