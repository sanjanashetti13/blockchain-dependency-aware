# Two-family exchange census

**Decision: NO-GO.** Do not add this neighborhood to the selector, and do not start an ML study of it. Pair removal stays off. The ranker fingerprint is still `e013e865fc1772d8c886cbb31e3d24f53fa00553a3c8d48a38f7df3887930bd0`.

The rule was fixed from the development instance `branch-cap12-seed51013` before the held-out rows were used. Held-out seeds `61011`–`61018` were already used for pair removal, so they are not a fresh sample. They were not used to change this rule. Sixty-four held-out instances, and four plans of one 20,000-transaction seed, do not support a significance claim.

## Exchange definition

Start from the ancestor fee-rate block. A selected anchor is a selected transaction with at least one selected descendant.

Two removals are enumerated, in txid order:

- `keep_anchor` removes the selected descendants and keeps the anchor.
- `drop_anchor` removes the anchor and those descendants.

The added family is an eligible transaction `R` that is not kept, plus two or three of its direct eligible children, in txid order. The added set is the ancestor closure of `R` and those children. A closure that is not entirely eligible is a structural reject and is not validated. The candidate block is the kept selection plus that closure. Conflicts and capacity are not filtered before validation. `validate_candidate` decides. A fee is credited only when the status is `pass` or `empty` and the fee is reliable. A strict increase is a positive delta against the ancestor fee. A missing fee is invalid, not zero.

This is the block the current one-package neighborhood cannot build: keep one parent, drop its selected children, and add a different parent with both children. It does not generate the two-for-one swap on `independent-cap12-seed51011`.

Enumeration order is anchor txid, removal mode, root txid, then combinations of size 2 and then size 3. The same inputs produce the same sequence.

## Data

Small grid, completed in full: 8 transactions, fees 3–40, sizes 2–6 vB, capacities 12 and 20 vB, structures independent, chain, branch, and conflicts. Development seeds `51011`–`51018`. Held-out seeds `61011`–`61018`. Exact fees are credited only when `exactness` is `exact`, `optimal` is true, and validation passed. Enumeration matched every exact fee that was compared.

Seed `13001`, four plans, 20,000 transactions, capacity 1,000,000 vB, uses the same generator settings as the fee-local-search pilot. Each plan stops at 48 validations or 8 seconds. A stop is an unfinished prefix. It is not reported as proof that no later exchange improves the fee. The exact solver does not accept these plans (`unsupported`).

## Small grids

| Split | Generated | Invalid | Valid, non-positive | Improving | Instances with an improving exchange | Exact fee matched by the best credited block |
|---|---:|---:|---:|---:|---:|---:|
| Development | 126 | 105 | 20 | 1 | 1 of 64 | 55 of 64 |
| Held-out | 150 | 126 | 24 | 0 | 0 of 64 | 55 of 64 |

All 128 scans finished. The one improving exchange is inside the 48-evaluation and 8-second budgets. Development validation time across 126 candidates is 0.006 s. Median end-to-end time per development instance is 0.003 s, most of it the ancestor block on instances that generate nothing.

`branch-cap12-seed51013`: ancestor and single-root local search stay at 62. The census removes `synthetic-51013-000002` and `synthetic-51013-000007`, adds `000001`, `000003`, and `000004`, and validates at 69 satoshis, size 12. That matches the exact block. One of the four generated exchanges improves. This is a block the current neighborhood does not return.

`independent-cap12-seed51011` stays at 61 against an exact fee of 67. Generated exchanges: 0. That gap is one transaction replacing two, not two sibling packages.

On 8 development instances the best exchange fee is the ancestor fee and the current local search is higher. The same is true on 8 held-out instances. Using this scan instead of local search would drop those fees. The scan does not emit an invalid block on those instances; it simply has no improving exchange.

Nine development exact gaps remain after the scan. One is the independent two-for-one case. The other eight are gaps the current local search already closes and this neighborhood does not.

Held-out produced no improving exchange. That is enough to refuse a claim that the development case is common. It is not enough to estimate a rate, and it is not a fresh held-out sample. A later rate estimate needs new seeds.

## Seed 13001

| Plan | Scan | Ancestor | Exchange | Local search | Exchange minus local search | Validations | Generation | Validation | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent | complete, 0 candidates | 10,470,645 | 10,470,645 | 10,470,645 | 0 | 0 | 0 s | 0 s | 2.37 s |
| Deep | stopped at 48 validations | 9,082,885 | 9,082,885 | 9,083,339 | −454 | 48 invalid | 1.42 s | 2.60 s | 6.70 s |
| Conflicts | stopped at 8 s | 9,736,633 | 9,736,633 | 9,736,750 | −117 | 44 invalid | 1.53 s | 3.64 s | 8.07 s |
| Mixed | stopped at 48 validations | 9,513,675 | 9,513,675 | 9,513,977 | −302 | 47 invalid, 1 non-positive | 1.35 s | 2.61 s | 6.68 s |

The independent plan really has no two-family candidate: depth 0 leaves no parent with two children. Its zero is a finished count. The other three plans are unfinished prefixes. None of those prefixes contains an improving exchange. Their best credited fee stays at the ancestor fee, so each is below the current local search by the gain that search already found. Deep and mixed validate about 18 candidates per validation-second and still spend most of the search budget. Conflicts exhausts the 8 seconds. The 0.1 percent bar is not applicable to an unfinished practical run, and the one finished plan gains 0 percent.

## Decision

The exchange family can represent the branch optimum the current neighborhood cannot. Across the finished grids it does so once in development and never in held-out. The large-pool prefix finds no additional validated fee inside the existing budget, and turning the scan on in place of local search would give back the few hundred satoshis local search already collects. That fails the 0.1 percent bar and the regression check. Further ML work on this label is not justified. A new frequency estimate would need new seeds and a finished large-pool scan, which this census does not authorize.

## Reproduce

```text
python -m pytest -q -p no:cacheprovider tests/test_two_family_exchange_census.py
python -m experiments.two_family_exchange_census.run_census
```

Machine-readable results: `experiment_outputs/two_family_exchange_census/summary.json` and `rows.jsonl`.
