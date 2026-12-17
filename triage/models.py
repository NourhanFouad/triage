"""Three baselines and two learned classifiers, all in plain Python.

The point of the comparison is the gap between a hand-written keyword rule and a
model that learns which phrases actually separate the intents.
"""

import math
import re
from collections import Counter, defaultdict

ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
WORD = re.compile(r"[0-9a-z\u0600-\u06FF]+")


def normalise(text):
    text = ARABIC_DIACRITICS.sub("", text.lower())
    return (text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
            .replace("ى", "ي").replace("ة", "ه"))


ENTITY = re.compile(r"\d+")
PRODUCTS = ("coffee grinder", "desk lamp", "running shoes", "headphones", "blender",
            "مطحنة قهوة", "لمبة مكتب", "جزمة رياضة", "سماعة", "خلاط")


def mask_entities(text):
    """Slot values carry no intent: mask order numbers and product names.

    Without this, "order 10432" is a rare feature that appears in every intent
    and the model spends its signal on it.
    """
    text = ENTITY.sub(" <num> ", text)
    for product in PRODUCTS:
        text = text.replace(product, " <product> ")
    return text


def words(text):
    return WORD.findall(normalise(mask_entities(text)))


def word_ngrams(text, order=(1, 2)):
    tokens = words(text)
    pieces = list(tokens)
    if 2 in order:
        pieces += ["%s_%s" % (a, b) for a, b in zip(tokens, tokens[1:])]
    return pieces


def char_ngrams(text, low=3, high=5):
    cleaned = re.sub(r"\s+", " ", normalise(text)).strip()
    pieces = []
    for size in range(low, high + 1):
        pieces += [cleaned[i:i + size] for i in range(max(0, len(cleaned) - size + 1))]
    return pieces


class MultinomialNB:
    """Multinomial naive Bayes over a tokeniser, with add-one smoothing."""

    def __init__(self, tokeniser=word_ngrams, alpha=1.0):
        self.tokeniser = tokeniser
        self.alpha = alpha

    def fit(self, texts, labels):
        self.labels = sorted(set(labels))
        self.counts = {label: Counter() for label in self.labels}
        self.totals = Counter()
        self.priors = Counter()
        vocabulary = set()
        for text, label in zip(texts, labels):
            pieces = self.tokeniser(text)
            self.counts[label].update(pieces)
            self.totals[label] += len(pieces)
            self.priors[label] += 1
            vocabulary.update(pieces)
        self.vocabulary_size = max(1, len(vocabulary))
        self.total_rows = sum(self.priors.values())
        return self

    def log_scores(self, text):
        pieces = Counter(self.tokeniser(text))
        scores = {}
        for label in self.labels:
            total = self.totals[label] + self.alpha * self.vocabulary_size
            score = math.log(self.priors[label] / self.total_rows)
            counts = self.counts[label]
            for piece, count in pieces.items():
                score += count * math.log((counts.get(piece, 0) + self.alpha) / total)
            scores[label] = score
        return scores

    def predict(self, texts):
        out = []
        for text in texts:
            scores = self.log_scores(text)
            out.append(max(scores, key=scores.get))
        return out


class BernoulliNB:
    """Presence/absence instead of counts, so message length cannot tilt the score."""

    def __init__(self, tokeniser=word_ngrams, alpha=1.0):
        self.tokeniser = tokeniser
        self.alpha = alpha

    def fit(self, texts, labels):
        self.labels = sorted(set(labels))
        present = {label: set() for label in self.labels}
        vocabulary = set()
        self.priors = Counter()
        for text, label in zip(texts, labels):
            pieces = set(self.tokeniser(text))
            present[label] |= pieces
            vocabulary |= pieces
            self.priors[label] += 1
        self.present = present
        self.vocabulary = sorted(vocabulary)
        self.total = sum(self.priors.values())
        return self

    def log_scores(self, text):
        pieces = set(self.tokeniser(text))
        scores = {}
        for label in self.labels:
            seen = self.present[label]
            documents = self.priors[label]
            prior = (documents + self.alpha) / (self.total + self.alpha * len(self.labels))
            score = math.log(prior)
            for piece in self.vocabulary:
                p = (1.0 + self.alpha) / (documents + 2 * self.alpha) if piece in seen else self.alpha / (documents + 2 * self.alpha)
                score += math.log(p) if piece in pieces else math.log(1.0 - p)
            scores[label] = score
        return scores

    def predict(self, texts):
        out = []
        for text in texts:
            scores = self.log_scores(text)
            out.append(max(scores, key=scores.get))
        return out


class Centroid:
    """TF-IDF vectors averaged per class, then nearest centroid by cosine.

    Length is normalised away, so a long polite message and a three-word angry one
    are compared on what they say rather than how much they say.
    """

    def __init__(self, tokeniser=word_ngrams):
        self.tokeniser = tokeniser

    def fit(self, texts, labels):
        tokenised = [Counter(self.tokeniser(text)) for text in texts]
        document_frequency = Counter()
        for counts in tokenised:
            document_frequency.update(counts.keys())
        total = len(texts)
        self.idf = {piece: math.log((1 + total) / (1 + frequency)) + 1.0
                    for piece, frequency in document_frequency.items()}
        self.labels = sorted(set(labels))
        centroids = {label: Counter() for label in self.labels}
        for counts, label in zip(tokenised, labels):
            for piece, count in counts.items():
                centroids[label][piece] += count * self.idf[piece]
        self.centroids = {}
        for label, counts in centroids.items():
            norm = math.sqrt(sum(value ** 2 for value in counts.values())) or 1.0
            self.centroids[label] = {piece: value / norm for piece, value in counts.items()}
        return self

    def _vector(self, text):
        counts = Counter(self.tokeniser(text))
        vector = {piece: count * self.idf.get(piece, 1.0) for piece, count in counts.items()}
        norm = math.sqrt(sum(value ** 2 for value in vector.values())) or 1.0
        return {piece: value / norm for piece, value in vector.items()}

    def predict(self, texts):
        out = []
        for text in texts:
            vector = self._vector(text)
            best, best_score = None, -1.0
            for label, centroid in self.centroids.items():
                score = sum(value * centroid.get(piece, 0.0) for piece, value in vector.items())
                if score > best_score:
                    best, best_score = label, score
            out.append(best)
        return out


class Ensemble:
    """Two naive Bayes models over different tokenisations, averaged in log space."""

    def __init__(self):
        self.word = MultinomialNB(word_ngrams)
        self.char = MultinomialNB(char_ngrams)

    def fit(self, texts, labels):
        self.word.fit(texts, labels)
        self.char.fit(texts, labels)
        return self

    def predict(self, texts):
        out = []
        for text in texts:
            word = self.word.log_scores(text)
            char = self.char.log_scores(text)
            combined = {label: word[label] + char[label] for label in word}
            out.append(max(combined, key=combined.get))
        return out


KEYWORDS = {
    "refund": ["refund", "return", "money back", "استرجاع", "استرداد", "ارجاع", "المبلغ"],
    "delivery_status": ["deliver", "parcel", "shipment", "arrive", "late", "توصيل", "الشحنة",
                        "يوصل", "متأخر", "الطلب"],
    "wrong_item": ["wrong item", "different colour", "different color", "not what i ordered",
                   "غلط", "مختلف", "لون مختلف"],
    "payment_failed": ["card was declined", "declined", "charged twice", "payment",
                       "الكارت", "اترفض", "اتخصم", "الدفع"],
    "cancel_order": ["cancel", "الغي", "ألغي", "الغاء"],
    "product_question": ["warranty", "difference between", "size", "ضمان", "الفرق"],
    "complaint": ["not helpful", "complaint", "complained", "escalat", "متعاون", "اشتكيت", "شكوى"],
}


class RuleBaseline:
    """The keyword list a support team writes first. Counts hits per intent."""

    def fit(self, texts, labels):
        return self

    def predict(self, texts):
        out = []
        for text in texts:
            lowered = normalise(text)
            best, best_hits = "other", 0
            for intent, keys in KEYWORDS.items():
                # Keywords are compared after the same normalisation as the text,
                # otherwise an Arabic key written with ة never matches.
                hits = sum(1 for key in keys if normalise(key) in lowered)
                if hits > best_hits:
                    best, best_hits = intent, hits
            out.append(best)
        return out


class UrgencyRule:
    """Urgency from the words customers use when they are angry."""

    def fit(self, texts, labels):
        return self

    def predict(self, texts):
        out = []
        for text in texts:
            lowered = normalise(text)
            urgent = any(word in lowered for word in
                         ["urgent", "immediately", "asap", "right now", "today", "unacceptable",
                          "فورا", "حالا", "النهاردة", "بسرعة", "محتاج", "محتاجه", "اشتكيت"])
            out.append("high" if urgent else "normal")
        return out
