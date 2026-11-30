# Method

## Splits
Each split has the form `feature <= threshold`, with integer thresholds from 1 to 9. The split with the highest information gain (based on entropy) is chosen.

## Full tree
The tree grows until each leaf holds one class or no split gives a gain.

## Pruning
Reduced error pruning: a second tree is grown on 80% of the rows. Working from the bottom up, a split is replaced by a leaf if that does not increase errors on the other 20%. The shuffle uses a fixed seed.

## Output format
Trees are printed as nested `if` and `else` blocks that end in `return 2` or `return 4`.
