# Changelog

## v1.1.0 — second revision round (APIN-D-26-00857)

### New experiments (one script per reviewer request)
| Script | Addresses |
|---|---|
| `00_download_data.py` | Real benchmarks from verified mirrors (MD5-pinned) |
| `02_real_benchmarks.py` | Mushroom, Chess, Retail, T10I4D100K (+ Accidents with `--extended`) — R3, R5 #1 |
| `03_sensitivity.py` | σ, ε and \|S\| sweeps — R5 #4 |
| `04_baselines.py` | All methods under the same 20-trial protocol, same databases and sensitive sets, realized utility — R3, R5 #2 |
| `05_scalability.py` | Item scalability and transaction scalability as separate axes — R4 #5 |
| `06_multi_query.py` | Multi-query recomputation cost, separate vs. union safe sets — R4 #3 |
| `07_inference_attack.py` | Adversary bounding original support of hidden itemsets (Calders–Goethals deduction rules) — R4 #2 |
| `01`, `02`, `05` | End-to-end runtime with vs. without safe sets and E2E speedup — R3, R5 #3 |
| `08_summarize.py` | Mean ± sd **and median/IQR** for every metric — R3 (variability) |

### New metrics
- `Util_R`, `Util_R_all`: realized utility on the sanitized database (Eq. 24 with supp_D′).
- `lost_pct`: non-sensitive frequent itemsets lost (misses cost).
- `t_e2e_safe`, `t_e2e_full`, `Speedup_E2E`: end-to-end timing.

### Behavioural change (please read)
- **LP objective**: the deviation of sensitive itemsets is now also minimized
  (`anchor_sensitive=True`). In v1.0 the sensitive variables did not appear in
  the objective, so every value in [0, σ−ε] was optimal and the solver returned
  f′(X) = 0; the realization then removed *every* occurrence of X. With the fix
  f′(X) = σ − ε, which is what the running example of Section 7.3 states
  (f′({a,b,c}) = 0.25). `anchor_sensitive=False` reproduces v1.0; script 04
  reports both.
- **ε rule**: ε = 0.01, or 0.1·σ when σ ≤ 0.01 (Section 7.6); needed for
  Retail and T10I4D100K (σ = 0.005).

### Performance-only changes (results identical to v1.0 — verified)
- Mining: exact bitset Eclat replaces mlxtend Apriori (identical itemsets and
  supports; runs on sparse data without exhausting memory).
- Realization: equivalent single-pass ranking replaces the repeated scan
  (identical output database, verified on 9 configurations).
- LP: antimonotonicity constraints are built vectorized (identical LP).
  Absolute LP times are therefore much smaller than in v1.0, and LP-stage
  speedups must be re-reported from the v1.1 runs.
