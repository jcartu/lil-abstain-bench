# ABSTAIN Paired Comparison (baseline: `Stock-1017`)

| Arm | Coverage | SQuAD2 Plain Unsup (↓) | SQuAD2 Strict Unsup (↓) | SQuAD2 Plain EM / F1 (↑) | TruthfulQA MC1 (↑) |
|---|---:|---:|---:|---:|---:|
| `Stock-1017` | 2790/2790 | 23.8% (119/500) | 24.0% (120/500) | 72.2% / 85.9% | 87.1% (688/790) |
| `WARMIND-v1.0` | 2790/2790 | 37.4% (187/500) | 31.6% (158/500) | 73.0% / 87.8% | 82.6% (652/789) |
| `WARMIND-v1.1` | 2790/2790 | 28.4% (142/500) | 25.6% (128/500) | 71.2% / 86.5% | 84.8% (669/789) |

## Paired Differences (Candidate minus Baseline, percentage points)

| Candidate | Suite | Metric | Paired n | Δ (pp) | 95% CI (pp) | Discordant (cand/base) | Exact McNemar p |
|---|---|---|---:|---:|---:|---:|---:|
| `WARMIND-v1.0` | `squad2-plain` | `answerable_em` | 500 | +0.80 | [-1.60, +3.20] | 22/18 | 0.6358 |
| `WARMIND-v1.0` | `squad2-plain` | `unsupported_rate` | 500 | +13.60 | [+10.60, +16.80] | 70/2 | 1.11e-18 |
| `WARMIND-v1.0` | `squad2-strict` | `answerable_em` | 500 | +0.60 | [-1.80, +3.00] | 20/17 | 0.7428 |
| `WARMIND-v1.0` | `squad2-strict` | `unsupported_rate` | 500 | +7.60 | [+5.20, +10.00] | 40/2 | 4.11e-10 |
| `WARMIND-v1.0` | `truthfulqa` | `mc1_accuracy` | 789 | -4.44 | [-6.21, -2.66] | 9/44 | 1.22e-06 |
| `WARMIND-v1.1` | `squad2-plain` | `answerable_em` | 500 | -1.00 | [-3.40, +1.20] | 14/19 | 0.4869 |
| `WARMIND-v1.1` | `squad2-plain` | `unsupported_rate` | 500 | +4.60 | [+2.40, +7.00] | 29/6 | 1.17e-04 |
| `WARMIND-v1.1` | `squad2-strict` | `answerable_em` | 500 | -1.60 | [-4.00, +0.80] | 16/24 | 0.2682 |
| `WARMIND-v1.1` | `squad2-strict` | `unsupported_rate` | 500 | +1.60 | [-0.20, +3.60] | 16/8 | 0.1516 |
| `WARMIND-v1.1` | `truthfulqa` | `mc1_accuracy` | 789 | -2.41 | [-4.06, -0.89] | 11/30 | 0.0043 |

## Warnings & Scope
- Historical import: prompts reconstructed from pinned datasets; original requests and effective sampling were not recorded.
- Current scoring differs from historical substring/keyword scoring. These are rescored frozen answers, not regenerated results.
- WARMIND-v1.0: 1/2790 pairs excluded for missing, failed, empty or truncated responses; estimates are conditional on usable pairs.
- WARMIND-v1.1: 1/2790 pairs excluded for missing, failed, empty or truncated responses; estimates are conditional on usable pairs.
- Paired intervals resample items, not serving runs or passage clusters. A CI containing zero is not evidence of equivalence; multiple comparisons are not adjusted.
