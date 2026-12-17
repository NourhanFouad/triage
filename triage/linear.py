"""Softmax regression trained with mini-batch SGD on sparse TF-IDF features.

Plain numpy and scipy: no framework, so the whole training run is readable.
"""

import numpy as np


class SoftmaxRegression:
    def __init__(self, classes, epochs=12, learning_rate=8.0, l2=1e-5, batch=128, seed=0):
        self.classes = list(classes)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2 = l2
        self.batch = batch
        self.seed = seed

    def fit(self, matrix, labels):
        index = {label: position for position, label in enumerate(self.classes)}
        targets = np.array([index[label] for label in labels])
        rows, features = matrix.shape
        self.weights = np.zeros((len(self.classes), features), dtype=np.float32)
        self.bias = np.zeros(len(self.classes), dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        for epoch in range(self.epochs):
            order = rng.permutation(rows)
            rate = self.learning_rate / (1.0 + 0.15 * epoch)
            for start in range(0, rows, self.batch):
                batch = order[start:start + self.batch]
                x = matrix[batch]
                logits = x @ self.weights.T + self.bias
                logits -= logits.max(axis=1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                probabilities[np.arange(len(batch)), targets[batch]] -= 1.0
                gradient = (probabilities.T @ x) / len(batch)
                self.weights -= rate * (gradient + self.l2 * self.weights)
                self.bias -= rate * probabilities.mean(axis=0)
        return self

    def predict(self, matrix):
        logits = matrix @ self.weights.T + self.bias
        return [self.classes[position] for position in logits.argmax(axis=1)]


class MajorityClass:
    """The baseline that says how much of the score is just class frequency."""

    def fit(self, matrix, labels):
        from collections import Counter
        self.label = Counter(labels).most_common(1)[0][0]
        return self

    def predict(self, matrix):
        return [self.label] * matrix.shape[0]
