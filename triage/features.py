"""Sparse TF-IDF over word and character n-grams, built with scipy."""

import math
import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from triage.massive import masked

WORD = re.compile(r"[0-9a-z\u0600-\u06FF]+|<num>")


def word_ngrams(text, low=1, high=2):
    tokens = WORD.findall(masked(text).lower())
    pieces = list(tokens)
    if high >= 2:
        pieces += ["%s_%s" % (a, b) for a, b in zip(tokens, tokens[1:])]
    return pieces


def char_ngrams(text, low=3, high=5):
    cleaned = re.sub(r"\s+", " ", masked(text).lower()).strip()
    pieces = []
    for size in range(low, high + 1):
        pieces += [cleaned[i:i + size] for i in range(max(0, len(cleaned) - size + 1))]
    return pieces


class Tfidf:
    """Fit on training text only: vocabulary and idf never see dev or test."""

    def __init__(self, analyser, min_df=2, sublinear=True):
        self.analyser = analyser
        self.min_df = min_df
        self.sublinear = sublinear

    def fit(self, texts):
        document_frequency = Counter()
        for text in texts:
            document_frequency.update(set(self.analyser(text)))
        self.vocabulary = {piece: index for index, (piece, frequency)
                           in enumerate(sorted((p, f) for p, f in document_frequency.items()
                                               if f >= self.min_df))}
        total = len(texts)
        self.idf = np.zeros(len(self.vocabulary), dtype=np.float32)
        for piece, index in self.vocabulary.items():
            self.idf[index] = math.log((1 + total) / (1 + document_frequency[piece])) + 1.0
        return self

    def transform(self, texts):
        rows, columns, values = [], [], []
        for row, text in enumerate(texts):
            counts = Counter(piece for piece in self.analyser(text) if piece in self.vocabulary)
            for piece, count in counts.items():
                weight = (1 + math.log(count)) if self.sublinear else float(count)
                rows.append(row)
                columns.append(self.vocabulary[piece])
                values.append(weight * self.idf[self.vocabulary[piece]])
        matrix = csr_matrix((values, (rows, columns)),
                            shape=(len(texts), len(self.vocabulary)), dtype=np.float32)
        norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A.ravel()
        norms[norms == 0] = 1.0
        return csr_matrix(matrix.multiply(1.0 / norms[:, None]))


class Combined:
    """Word and character features side by side."""

    def __init__(self, min_df=2):
        self.word = Tfidf(word_ngrams, min_df=min_df)
        self.char = Tfidf(char_ngrams, min_df=min_df)

    def fit(self, texts):
        self.word.fit(texts)
        self.char.fit(texts)
        return self

    def transform(self, texts):
        from scipy.sparse import hstack
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()
