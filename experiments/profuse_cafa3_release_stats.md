# profuse CAFA3 Release Statistics

Computed from the local release payloads:

- `/cta/users/guludogan/profuse/data/releases/profuse-cafa3.zip`
- `/cta/users/guludogan/profuse/data/releases/profuse-cafa3-L-min10.zip`
- `/cta/users/guludogan/profuse/data/releases/profuse-cafa3-L-min50.zip`

The zip payloads were used as the source of truth because the extracted
`data/benchmarks/profuse-cafa3-l-*` copies are missing or empty for `val`.

## Split Sizes And Total Label Counts

`Total unique labels` means unique GO terms across all exported annotations.

| Dataset | Train | Val | Test | Total proteins | Total unique labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| `profuse-cafa3` | 60,171 | 6,670 | 3,328 | 70,169 | 24,521 |
| `profuse-cafa3-L-min10` | 66,840 | 0 | 3,328 | 70,168 | 11,848 |
| `profuse-cafa3-L-min50` | 66,840 | 0 | 3,328 | 70,168 | 4,907 |

## Per-Aspect Statistics

`Proteins` counts unique proteins with at least one annotation in that aspect,
so these counts are not additive across aspects.

`Labels all/train` means:

- unique GO terms across all exported splits
- unique GO terms in the training split only

### profuse-cafa3

| Aspect | Proteins | Labels all/train |
| --- | ---: | ---: |
| `MFO` | 36,171 | 6,019 / 5,757 |
| `BPO` | 52,943 | 16,207 / 15,725 |
| `CCO` | 50,422 | 2,202 / 2,146 |
| `blank` | 136 | 99 / 0 |

### profuse-cafa3-L-min10

| Aspect | Proteins | Labels all/train |
| --- | ---: | ---: |
| `MFO` | 36,159 | 1,807 / 1,807 |
| `BPO` | 52,935 | 8,819 / 8,819 |
| `CCO` | 50,420 | 1,123 / 1,123 |
| `blank` | 136 | 99 / 0 |

### profuse-cafa3-L-min50

| Aspect | Proteins | Labels all/train |
| --- | ---: | ---: |
| `MFO` | 36,129 | 633 / 633 |
| `BPO` | 52,935 | 3,642 / 3,642 |
| `CCO` | 50,420 | 533 / 533 |
| `blank` | 136 | 99 / 0 |

## Test Subset Protein Counts

The `test.csv` subset manifest is identical across all three releases.

### Disjoint Sequence Identity Bins

| Bin | Proteins |
| --- | ---: |
| `<30` | 267 |
| `30-40` | 167 |
| `40-50` | 220 |
| `50-70` | 424 |
| `70-95` | 1,309 |
| `>=95` | 941 |

### Cumulative Subset Sizes

| Subset | Proteins |
| --- | ---: |
| `seq_30` | 267 |
| `seq_40` | 434 |
| `seq_50` | 654 |
| `seq_70` | 1,078 |
| `seq_95` | 2,387 |
| `seq_hard` | 267 |
| `seq_medium` | 811 |
| `seq_easy` | 2,250 |

## Notes

- `profuse-cafa3-L-min10` and `profuse-cafa3-L-min50` both ship with an empty
  `val` split in the release payloads.
- Relative to `profuse-cafa3`, both label-filtered releases drop one non-test
  protein: `Q9P6N6`.
- `profuse-cafa3` contains a small `blank`-aspect bucket with 145 annotations
  spanning 99 GO terms and 136 proteins.
- In `profuse-cafa3`, 6 GO terms appear under both `blank` and a standard
  aspect tag, so per-aspect label counts are not perfectly additive there.
