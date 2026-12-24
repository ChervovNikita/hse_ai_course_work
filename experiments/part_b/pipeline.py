"""Transform new texts using fitted, serializable Part B state."""

import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import hstack

LABELS = np.arange(1, 6)
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
WB_MARKERS = re.compile(r"(?m)^(?:Достоинства|Недостатки):[ \t]*")
EMOJI = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]")
SENTENCE_BOUNDARY = re.compile(r"(?<!\d)\.|\.(?!\d)|[!?…]+|\n+")
NEGATIONS = {
    "wb": frozenset(("не", "ни", "нет", "нету", "без", "нельзя", "никогда", "никто", "ничто", "ничего", "нигде", "никак")),
    "amazon": frozenset(("no", "not", "never", "neither", "nor", "none", "nobody", "nothing", "nowhere", "without", "cannot")),
}


def normalize(text):
    text = EMOJI.sub(lambda match: f" emoji{ord(match.group()):x} ", text.lower().replace("ё", "е"))
    return re.sub(r"\d+", "0", re.sub(r"!+", " excl ", text))


def statistics(texts, platform, columns):
    import emoji

    def values(text):
        text = (WB_MARKERS.sub("", text) if platform == "wb" else text).strip()
        words = WORD.findall(text)
        tokens = [word.casefold().replace("’", "'") for word in words]
        neg = sum(word in NEGATIONS[platform] or (platform == "amazon" and word.endswith("n't")) for word in tokens)
        punct = Counter(text)
        named = {
            "words": len(words), "chars": len(text), "emoji_count": emoji.emoji_count(text),
            "sentences": sum(bool(WORD.search(segment)) for segment in SENTENCE_BOUNDARY.split(text)),
            "uppercase_word_share": sum(
                word.isupper() and sum(char.isalpha() for char in word) >= 2 for word in words
            ) / max(len(words), 1),
            "negation_count": neg, "negation_share": neg / max(len(words), 1), "has_negation": bool(neg),
        }
        return [punct[name[6:]] if name.startswith("punct_") else named[name] for name in columns]

    return np.asarray([values(text) for text in texts], dtype=np.float32)


def linear_matrix(state, texts):
    if state["normalize"]:
        texts = [normalize(text) for text in texts]
    blocks = [vectorizer.transform(texts) for vectorizer in state["vectorizers"]]
    return blocks[0] if len(blocks) == 1 else hstack(blocks, format="csr")


def member_scores(model, matrix):
    if not np.array_equal(model.classes_, LABELS):
        raise ValueError("Expected five ordered rating classes")
    if hasattr(model, "predict_proba"):
        return np.log(np.clip(model.predict_proba(matrix), 1e-12, None))
    return model.decision_function(matrix)


def linear_scores(state, matrix):
    return np.mean([member_scores(model, matrix) / scale for model, scale in state["members"]], axis=0)


def project(matrix, directions):
    result = np.empty((matrix.shape[0], directions.shape[1]), dtype=np.float32, order="F")
    for start in range(0, matrix.shape[0], 4096):
        result[start:start + 4096] = matrix[start:start + 4096] @ directions
    return result


def cat_matrix(state, texts, *, stack_scores=None):
    words = state["vectorizer"].transform(texts)
    selected = words[:, state["columns"]].tocsr()
    if extra := state.get("additional"):
        selected = hstack((selected, extra.transform(texts)), format="csr")
    if "svd" not in state:
        return selected
    blocks = [pd.DataFrame.sparse.from_spmatrix(selected.tocsc()), pd.DataFrame(project(words, state["svd"]))]
    dense = []
    if "lda" in state:
        dense.append(state["lda"].transform(state["counter"].transform(texts)).astype(np.float32, copy=False))
    if "stack" in state:
        scores = stack_scores if stack_scores is not None else linear_scores(
            state["stack"], linear_matrix(state["stack"], texts),
        )
        dense.append(scores)
    if "stats" in state:
        dense.append(statistics(texts, state["platform"], state["stats"]))
    if dense:
        blocks.append(pd.DataFrame(np.column_stack(dense), copy=False))
    return pd.concat(blocks, axis=1, ignore_index=True, copy=False)


def raw_scores(artifact, texts):
    state = artifact["features"]
    if artifact["kind"] == "linear":
        return linear_scores(state, linear_matrix(state, texts))
    return artifact["model"].predict(
        cat_matrix(state, texts), prediction_type="RawFormulaVal", thread_count=1,
    )


def decode(logits, shifts, decoding="argmax"):
    if logits.ndim != 2 or logits.shape[1] != len(LABELS) or np.shape(shifts) != (len(LABELS),):
        raise ValueError("Expected five scores and five shifts")
    if not np.isfinite(logits).all() or not np.isfinite(shifts).all():
        raise ValueError("Invalid rating scores or shifts")
    if decoding == "shift_5":
        other = np.argmax(logits[:, :4], axis=1)
        # Match the notebook's strict boundary, including nextafter candidates.
        gap = logits[np.arange(len(logits)), other] - logits[:, 4]
        return np.where(shifts[4] > gap, 5, other + 1)
    return LABELS[np.argmax(logits + shifts, axis=1)]


def predict(artifact, texts):
    return decode(raw_scores(artifact, texts), artifact["shifts"], artifact["training_config"]["decoding"])
