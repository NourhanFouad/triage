"""MASSIVE 1.1 intent and scenario classification, on the dataset's own splits.

Training settings were chosen on the dev partition (12 epochs at learning rate 8
with 15% decay was the best dev point; more epochs stopped helping). The test
partition is scored once, after that choice, and cached in data/predictions_*.json
so re-running the report does not retrain.
"""

import json
import pathlib

from triage.features import Combined
from triage.linear import MajorityClass, SoftmaxRegression
from triage.massive import labels, load, split

INTENT_EPOCHS = 12
SCENARIO_EPOCHS = 6


def macro_f1(gold, predicted, classes):
    rows = {}
    for label in classes:
        tp = sum(1 for g, p in zip(gold, predicted) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, predicted) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, predicted) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows[label] = {"precision": round(precision, 3), "recall": round(recall, 3),
                       "f1": round(f1, 3), "support": tp + fn}
    # Classes with no test support (a handful of MASSIVE intents) carry no
    # information and would only drag the average down.
    scored = [row["f1"] for row in rows.values() if row["support"] > 0]
    macro = sum(scored) / len(scored) if scored else 0.0
    accuracy = sum(1 for g, p in zip(gold, predicted) if g == p) / len(gold) if gold else 0.0
    return {"macro_f1": round(macro, 3), "accuracy": round(accuracy, 3), "per_label": rows}


def matrices(root="."):
    """Vectorise once and cache: TF-IDF is fit on the training partition only."""
    from scipy.sparse import load_npz, save_npz
    cache = pathlib.Path(root) / "data" / "features"
    rows = load(root)
    train, dev, test = split(rows, "train"), split(rows, "dev"), split(rows, "test")
    if pathlib.Path(str(cache) + ".train.npz").exists():
        return (train, dev, test, load_npz(str(cache) + ".train.npz"),
                load_npz(str(cache) + ".dev.npz"), load_npz(str(cache) + ".test.npz"))
    vectoriser = Combined(min_df=3).fit([row["text"] for row in train])
    train_matrix = vectoriser.transform([row["text"] for row in train])
    dev_matrix = vectoriser.transform([row["text"] for row in dev])
    test_matrix = vectoriser.transform([row["text"] for row in test])
    for name, matrix in (("train", train_matrix), ("dev", dev_matrix), ("test", test_matrix)):
        save_npz(str(cache) + ".%s.npz" % name, matrix)
    return train, dev, test, train_matrix, dev_matrix, test_matrix


def block(field, epochs, root="."):
    """Train one head, score dev and test, cache the predictions."""
    train, dev, test, train_matrix, dev_matrix, test_matrix = matrices(root)
    classes = labels(train, field)
    model = SoftmaxRegression(classes, epochs=epochs)
    model.fit(train_matrix, [row[field] for row in train])
    dev_predicted = model.predict(dev_matrix)
    test_predicted = model.predict(test_matrix)
    majority = MajorityClass().fit(train_matrix, [row[field] for row in train])
    payload = {"classes": classes,
               "dev": {"gold": [row[field] for row in dev], "softmax": dev_predicted,
                       "majority": majority.predict(dev_matrix)},
               "test": {"gold": [row[field] for row in test], "softmax": test_predicted,
                        "majority": majority.predict(test_matrix),
                        "locale": [row["locale"] for row in test]}}
    pathlib.Path(root, "data", "predictions_%s.json" % field).write_text(
        json.dumps(payload, ensure_ascii=False))
    return payload


def report(root="."):
    rows = load(root)
    train, dev, test = split(rows, "train"), split(rows, "dev"), split(rows, "test")
    results = {}
    for field in ("intent", "scenario"):
        payload = json.loads(pathlib.Path(root, "data", "predictions_%s.json" % field).read_text())
        classes = payload["classes"]
        entry = {}
        for name in ("majority", "softmax"):
            dev_score = macro_f1(payload["dev"]["gold"], payload["dev"][name], classes)
            test_score = macro_f1(payload["test"]["gold"], payload["test"][name], classes)
            test_score["dev_macro_f1"] = dev_score["macro_f1"]
            entry[name] = test_score
        entry["chosen"] = "softmax" if entry["softmax"]["dev_macro_f1"] >= entry["majority"]["dev_macro_f1"] else "majority"
        entry["classes"] = len(classes)
        results[field] = entry
    by_language = {}
    payload = json.loads(pathlib.Path(root, "data", "predictions_intent.json").read_text())
    for locale in ("en", "ar"):
        index = [position for position, value in enumerate(payload["test"]["locale"]) if value == locale]
        by_language[locale] = macro_f1([payload["test"]["gold"][i] for i in index],
                                       [payload["test"]["softmax"][i] for i in index],
                                       payload["classes"])
    return {"train": len(train), "dev": len(dev), "test": len(test),
            "features": int(matrices(root)[3].shape[1]),
            "results": results, "by_language": by_language}


def main():
    result = report()
    print("MASSIVE 1.1 · en-US + ar-SA · train %d / dev %d / test %d · %d features"
          % (result["train"], result["dev"], result["test"], result["features"]))
    for field in ("intent", "scenario"):
        entry = result["results"][field]
        print("\n%s (%d classes)" % (field, entry["classes"]))
        for name in ("majority", "softmax"):
            row = entry[name]
            print("  %-10s test macro-F1 %.3f  accuracy %.3f  dev macro-F1 %.3f%s"
                  % (name, row["macro_f1"], row["accuracy"], row["dev_macro_f1"],
                     "  <- chosen" if name == entry["chosen"] else ""))
    print("\nintent by language: en %.3f · ar %.3f"
          % (result["by_language"]["en"]["macro_f1"], result["by_language"]["ar"]["macro_f1"]))
    worst = sorted(result["results"]["intent"]["softmax"]["per_label"].items(),
                   key=lambda item: item[1]["f1"])[:8]
    print("\nweakest intents:")
    for label, row in worst:
        print("  %-28s F1 %.2f  support %d" % (label, row["f1"], row["support"]))
    pathlib.Path("results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("\nwrote results.json")


if __name__ == "__main__":
    main()
