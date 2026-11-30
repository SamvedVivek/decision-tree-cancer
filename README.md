# Decision Tree for Breast Cancer Classification

A decision tree classifier written in plain Python, using entropy splits and reduced error pruning.

## Files
| File | Purpose |
| --- | --- |
| `decision_tree.py` | Builds, prunes and applies the trees |
| `docs/method.md` | How splitting and pruning work |
| `data/README.md` | Dataset and format |

## Usage
Needs Python 3 only.

```bash
python decision_tree.py data/stump.csv data/train.csv data/test.csv
```

The three files are used for the single split summary, training and prediction. All three can be the same format.

## Notes
This is an earlier version of the project and does not include the competition tree search. It is a study project and must not be used for diagnosis.

## Licence
MIT. See `LICENSE`.
