"""Text preprocessing: lowercase -> tokenize -> English stopword removal ->
Snowball (Porter2) stem.

Used by the generation gate (concept anchors), the corpus metrics and
word-overlap groups, and the BM25 baseline.

Stopword list: the 179-word NLTK English list, embedded directly. It includes
contraction fragments (e.g. "t", "don", "ve") because the tokenizer drops
punctuation, so "don't" becomes "don" and "t".
"""

import re

import snowballstemmer

_STEMMER = snowballstemmer.stemmer("english")

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS: frozenset[str] = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his",
    "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "should", "now", "d", "ll",
    "m", "o", "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn",
    "hadn", "hasn", "haven", "isn", "ma", "mightn", "mustn", "needn",
    "shan", "shouldn", "wasn", "weren", "won", "wouldn",
})


def tokenize(text: str) -> list[str]:
    """Lowercase, extract alphanumeric tokens (drops all punctuation)."""
    return _TOKEN_RE.findall(text.lower())


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS]


def stem(tokens: list[str]) -> list[str]:
    """Snowball (Porter2) stemming, applied via snowballstemmer.stemWords
    for its batch efficiency (single call, not one per token)."""
    return _STEMMER.stemWords(tokens)


def process(text: str) -> list[str]:
    """Canonical default pipeline: tokenize -> stopword removal -> stem."""
    return stem(remove_stopwords(tokenize(text)))
