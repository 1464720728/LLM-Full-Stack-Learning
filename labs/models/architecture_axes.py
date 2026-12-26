"""M20. Four small contrasts, no model weights or network required."""
import numpy as np
from .core import softmax


def depth_routes(scores, k, *, causal):
    """Compare full-sequence top k with a prefix-based online policy."""
    if type(k) is not int or k <= 0:
        raise ValueError("positive capacity required")
    def winners(stop):
        return sorted(range(stop), key=lambda i: (-scores[i], i))[:k]
    if causal:
        return [i in winners(i + 1) for i in range(len(scores))]
    chosen = set(winners(len(scores)))
    return [i in chosen for i in range(len(scores))]


def suffix_read(tokens, h, table):
    """Deterministic bigram addressing, one table and a simple scalar gate."""
    if len(tokens) != len(h) or len(table) == 0 or table.shape[1:] != h.shape[1:]:
        raise ValueError("need matching hidden rows and nonempty table")
    result = np.array(h, dtype=float)
    addresses = [None]
    for t in range(1, len(tokens)):
        slot = (int(tokens[t - 1]) * 31 + int(tokens[t])) % len(table)
        value = table[slot]
        score = float(h[t] @ value) / np.sqrt(len(value))
        gate = float(softmax([0, score])[1])
        result[t] += gate * value
        addresses.append(slot)
    return result, addresses if len(tokens) else []


def prediction_rows(tokens, extra):
    """A row contains input index, teacher-forced additional ids, label."""
    if type(extra) is not int or extra < 0:
        raise ValueError("invalid extra depth")
    return [(i, list(tokens[i + 1:i + extra + 1]), tokens[i + extra + 1])
            for i in range(len(tokens) - 1 - extra)]


def auxiliary_step(hidden, tokens, embeddings, projection, head):
    """One causal *pointwise* teaching module, omitting the Transformer block."""
    if len(hidden) != len(tokens) or len(tokens) < 3:
        raise ValueError("need at least three aligned rows")
    shifted = embeddings[np.asarray(tokens[1:-1])]
    joined = np.concatenate((hidden[:-2], shifted), axis=1)
    return np.tanh(joined @ projection) @ head, np.array(tokens[2:])


def fill_step(ids, logits, count=1, mask=-1):
    """Freeze the most confident masked positions in parallel. Deterministic."""
    if type(count) is not int or count < 1 or len(ids) != len(logits):
        raise ValueError("positive count and aligned positions required")
    out = list(ids)
    probabilities = softmax(logits)
    candidates = [i for i, token in enumerate(ids) if token == mask]
    winners = sorted(candidates, key=lambda i: (-probabilities[i].max(), i))[:count]
    for i in winners:
        out[i] = int(probabilities[i].argmax())
    return out


def demo():
    for scores in ([2, 1, 0], [2, 1, 9]):
        print("global", depth_routes(scores, 1, causal=False),
              "online", depth_routes(scores, 1, causal=True))
    ids = [2, 4, 1, 3]
    print("addresses", suffix_read(ids, np.zeros((4, 1)), np.arange(5.)[:, None])[1])
    print("next", prediction_rows(ids, 0), "extra", prediction_rows(ids, 1))
    print("fill", fill_step([1, -1, -1], [[0, 100], [0, 1], [3, 0]]))


if __name__ == "__main__":
    demo()
