"""M18. Shared weights, independent histories and a two-stream teaching variant."""
from dataclasses import dataclass
import numpy as np
from .core import DecoderConfig, TinyDecoder, rms_norm, swiglu, grouped_attention, merge_heads


def schedule(before, middle, after, cycles):
    sizes = before, middle, after, cycles
    if any(type(n) is not int or n < 0 for n in sizes) or not middle or not cycles:
        raise ValueError("need nonnegative ends, a nonempty core and positive passes")
    end = before + middle
    return (list(range(before)) + list(range(before, end)) * cycles
            + list(range(end, end + after)))


def dual_read(q, first, local, indices):
    """One query. Local keys already carry the correct absolute rotation."""
    # The same position can legitimately occur in BOTH representations.
    keys = np.concatenate((first[0][:, indices], local[0]), axis=1)
    values = np.concatenate((first[1][:, indices], local[1]), axis=1)
    return grouped_attention(q, keys, values)


@dataclass
class History:
    count: int
    visits: list


class LoopDecoder:
    """A fixed four-layer toy with two shared middle layers. No trained weights."""
    def __init__(self, cycles=2, hybrid=False, window=2, budget=2):
        self.order = schedule(1, 2, 1, cycles)
        if hybrid and cycles != 2:
            raise ValueError("hybrid demo uses two passes")
        if any(type(n) is not int or n < 1 for n in (budget, window)):
            raise ValueError("window and budget must be positive")
        self.model = TinyDecoder(DecoderConfig(layers=4))
        self.hybrid = hybrid
        self.window = window
        self.budget = budget

    def expanded(self):
        """Independent reference execution through TinyDecoder's dense forward."""
        ref = TinyDecoder(DecoderConfig(layers=len(self.order)))
        ref.embedding, ref.output = self.model.embedding, self.model.output
        ref.blocks = [self.model.blocks[i] for i in self.order]
        return ref

    def step(self, token, history=None):
        from .core import split_heads, rope
        c = self.model.config
        if not isinstance(token, (int, np.integer)) or not 0 <= token < c.vocab:
            raise ValueError("invalid token id")
        if history is None:
            history = History(0, [None] * len(self.order))
        t = history.count
        if len(history.visits) != len(self.order):
            raise ValueError("one slot per visit required")
        x = self.model.embedding[[token]]
        new, selected, trace = [], {}, []
        for visit, layer in enumerate(self.order):
            b = self.model.blocks[layer]
            previous = history.visits[visit]
            local = self.hybrid and visit in (3, 4)
            expected = min(self.window, t) if local else t
            if (previous is None and expected) or (previous is not None and
                    any(a.shape[1] != expected for a in previous)):
                raise ValueError("history length mismatch")
            gate = 1.
            sites = []
            if self.hybrid and layer in (1, 2):
                z = rms_norm(x)
                pos = np.array([t])
                q = rope(split_heads(z @ b["q"], c.heads), pos)
                k = rope(split_heads(z @ b["k"], c.kv_heads), pos)
                v = split_heads(z @ b["v"], c.kv_heads)
                if previous is not None:
                    k = np.concatenate([previous[0], k], axis=1)
                    v = np.concatenate([previous[1], v], axis=1)
                if not local:
                    # Toy ranking uses one head. A real learned indexer is separate.
                    scores = k[0] @ q[0, 0]
                    ids = np.argsort(-scores, kind="stable")[:self.budget]
                    selected[layer] = ids
                    state = k, v
                    y, _ = grouped_attention(q, k[:, ids], v[:, ids])
                    sites = [(1, int(i)) for i in ids]
                else:
                    state = (k[:, -self.window:].copy(), v[:, -self.window:].copy())
                    ids = selected[layer]
                    y, _ = dual_read(q, new[visit - 2], state, ids)
                    sites = ([(1, int(i)) for i in ids] +
                             [(2, i) for i in range(max(0, t + 1 - self.window), t + 1)])
                out = merge_heads(y) @ b["o"]
                # Deliberately simple illustration: per-token, pass-dependent gate.
                bias = 1. if local else -1.
                gate = float(1 / (1 + np.exp(-(bias + z[0, 0]))))
            else:
                out, state = self.model._attn(rms_norm(x), b, np.array([t]), previous)
            candidate = x + out
            candidate = candidate + swiglu(rms_norm(candidate), b["gate"], b["up"], b["down"])
            x = x + gate * (candidate - x)
            trace.append((layer, gate, sites))
            new.append(state)
        return (rms_norm(x) @ self.model.output)[0], History(t + 1, new), trace


def demo():
    tokens = [3, 7, 2, 5, 9]
    print("GLM layout:", len(set(schedule(26, 28, 24, 2))), len(schedule(26, 28, 24, 2)))
    for hybrid in [False, True]:
        model = LoopDecoder(hybrid=hybrid)
        history, rows = None, []
        for token in tokens:
            row, history, trace = model.step(token, history)
            rows.append(row)
        print("order", model.order, "stored", [k.shape[1] for k, v in history.visits])
        if hybrid:
            print("visit 3 reads", trace[3][2], "gate", round(trace[3][1], 4))
        else:
            np.testing.assert_allclose(rows, model.expanded().forward(tokens), atol=1e-12)
            print("incremental matches expanded dense decoder")


if __name__ == "__main__":
    demo()
