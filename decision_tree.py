import math
import random

# row layout: [id, x2, x3, x4, x5, x6, x7, x8, x9, x10, label]
# so feature xN lives at index N-1, label is the last value (2 benign, 4 malignant)

PART1_FEATURES = [7, 10, 5, 6, 4, 9]   # the features field on the page
ALL_FEATURES   = [2, 3, 4, 5, 6, 7, 8, 9, 10]

def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.replace(",", " ").split()]
            if any(p in ("?", "", "NA") for p in parts):
                continue
            rows.append([int(p) for p in parts])
    return rows

def counts(rows):
    b = sum(1 for r in rows if r[-1] == 2)
    m = sum(1 for r in rows if r[-1] == 4)
    return b, m

def entropy(rows):
    n = len(rows)
    if n == 0:
        return 0.0
    b, m = counts(rows)
    h = 0.0
    for c in (b, m):
        if c > 0:
            p = c / n
            h -= p * math.log2(p)
    return h

def split(rows, fn, t):
    # left = satisfies xN <= t ("below"), right = xN > t ("above")
    left  = [r for r in rows if r[fn - 1] <= t]
    right = [r for r in rows if r[fn - 1] > t]
    return left, right

def info_gain(rows, fn, t):
    n = len(rows)
    left, right = split(rows, fn, t)
    if not left or not right:
        return -1.0
    child = len(left) / n * entropy(left) + len(right) / n * entropy(right)
    return entropy(rows) - child

def best_split(rows, features):
    # search integer thresholds 1..9 over the allowed features, pick max gain
    best = None
    for fn in features:
        for t in range(1, 10):
            ig = info_gain(rows, fn, t)
            if ig <= 0:
                continue
            if best is None or ig > best[0] + 1e-12:
                best = (ig, fn, t)
    return best  # (gain, feature, threshold) or None

def majority(rows):
    b, m = counts(rows)
    return 2 if b >= m else 4

def build(rows, features):
    b, m = counts(rows)
    if b == 0 or m == 0:                 # pure node -> leaf
        return {"leaf": majority(rows)}
    bs = best_split(rows, features)
    if bs is None:                       # no useful split -> leaf
        return {"leaf": majority(rows)}
    _, fn, t = bs
    left, right = split(rows, fn, t)
    return {
        "feature": fn, "thr": t,
        "left":  build(left, features),
        "right": build(right, features),
        "rows":  len(rows),
    }

def predict(node, row):
    while "leaf" not in node:
        node = node["left"] if row[node["feature"] - 1] <= node["thr"] else node["right"]
    return node["leaf"]

def depth(node):
    if "leaf" in node:
        return 0
    return 1 + max(depth(node["left"]), depth(node["right"]))

def n_nodes(node):
    if "leaf" in node:
        return 1
    return 1 + n_nodes(node["left"]) + n_nodes(node["right"])

def fmt(node, indent=0):
    pad = "    " * indent
    if "leaf" in node:
        return f"{pad}return {node['leaf']}"
    s  = f"{pad}if (x{node['feature']} <={node['thr']})\n"
    s += fmt(node["left"], indent + 1) + "\n"
    s += f"{pad}else\n"
    s += fmt(node["right"], indent + 1)
    return s

# reduced error pruning against a validation set
def prune(node, val):
    if "leaf" in node:
        return node
    left_val  = [r for r in val if r[node["feature"] - 1] <= node["thr"]]
    right_val = [r for r in val if r[node["feature"] - 1] >  node["thr"]]
    node["left"]  = prune(node["left"],  left_val)
    node["right"] = prune(node["right"], right_val)
    if "leaf" in node["left"] and "leaf" in node["right"]:
        err_split = sum(1 for r in val if predict(node, r) != r[-1])
        leaf_label = majority(val) if val else node["left"]["leaf"]
        err_leaf  = sum(1 for r in val if r[-1] != leaf_label)
        if err_leaf <= err_split:
            return {"leaf": leaf_label}
    return node

def predict_file(node, test_rows):
    return [predict(node, r) for r in test_rows]


if __name__ == "__main__":
    import sys
    # usage: python decision_tree.py <part1_train.csv> <full_train.csv> <test.csv>
    # if a file is missing, that block is skipped
    p1   = sys.argv[1] if len(sys.argv) > 1 else None
    full = sys.argv[2] if len(sys.argv) > 2 else None
    test = sys.argv[3] if len(sys.argv) > 3 else None

    if p1:
        rows = load(p1)
        b, m = counts(rows)
        print("Q1 (benign, malignant):", f"{b}, {m}")
        bs = best_split(rows, PART1_FEATURES)
        ig, fn, t = bs
        left, right = split(rows, fn, t)
        lb, lm = counts(left); rb, rm = counts(right)
        # order: below-benign, above-benign, below-malignant, above-malignant
        print(f"Q2 stump = x{fn} <= {t}:", f"{lb}, {rb}, {lm}, {rm}")
        print("Q3 info gain:", f"{round(ig, 4):.4f}")

    if full:
        rows = load(full)
        tree = build(rows, ALL_FEATURES)
        print("\nQ4 tree (Part 2, unpruned):")
        print(fmt(tree))
        print("Q5 max depth:", depth(tree), " (nodes:", n_nodes(tree), ")")
        if test:
            tr = load(test)
            preds = predict_file(tree, tr)
            print("Q6 labels:", ",".join(str(p) for p in preds))

        # pruned version on a held-out validation split
        random.seed(0)
        shuffled = rows[:]
        random.shuffle(shuffled)
        cut = int(len(shuffled) * 0.8)
        tr_part, val_part = shuffled[:cut], shuffled[cut:]
        ptree = build(tr_part, ALL_FEATURES)
        ptree = prune(ptree, val_part)
        print("\nQ7 tree (Part 2, pruned):")
        print(fmt(ptree))
        print("pruned depth:", depth(ptree), " nodes:", n_nodes(ptree))
        if test:
            tr = load(test)
            preds = predict_file(ptree, tr)
            print("Q8 labels:", ",".join(str(p) for p in preds))
