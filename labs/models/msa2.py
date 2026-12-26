"""M19. Single-document, single-query NumPy reference for MSA2 data flow."""
import math
import numpy as np
from .core import softmax, rope, rms_norm


def lookahead_input(layer, inputs, after_attention, norm_gain):
    """Only early activations are shared; always use the target layer's gain."""
    if type(layer) is not int or layer < 0:
        raise ValueError("invalid layer")
    source = inputs[layer] if layer < 2 else after_attention[layer - 2]
    return rms_norm(np.asarray(source, dtype=float)) * norm_gain[layer]


def main_qkv(normalized_q, shared, position, rotary):
    """One query (H,D), raw cache (T,D). Token positions start at zero."""
    q, c = map(lambda a: np.asarray(a, dtype=float), (normalized_q, shared))
    if (q.ndim != 2 or c.ndim != 2 or q.shape[1] != c.shape[1] or
            not 0 < rotary < c.shape[1] or rotary % 2 or not 0 <= position < len(c)):
        raise ValueError("expected equal widths and a positive even partial rotation")
    c = c[:position + 1]
    rotated_q = rope(q[:, None, :rotary], np.array([position]))[:, 0]
    rotated_k = rope(c[None, :, :rotary], np.arange(len(c)))[0]
    q = np.concatenate((rotated_q, q[:, rotary:]), axis=1)
    k = np.concatenate((rotated_k, c[:, rotary:]), axis=1)
    return q, k, c[:, rotary:]


def pool(keys, probe):
    """Learned-query pooling on one visible window of index keys."""
    logits = keys @ probe / math.sqrt(keys.shape[1])
    return softmax(logits) @ keys


def select(iq, ik, probe, position, block=16, group=4, budget=128, local=1):
    """Index inputs have already received their positional transformation.

    Use one partial trailing window and force the current block by default.
    Stable ties go to the earlier block. No mixing across documents.
    """
    if any(type(x) is not int or x <= 0 for x in (block, group, budget, local)):
        raise ValueError("sizes must be positive integers")
    if block % group or not 0 <= position < len(ik):
        raise ValueError("windows must divide a block; position must exist")
    visible = ik[:position + 1]
    scores = []
    for start in range(0, len(visible), block):
        stop = min(start + block, len(visible))
        reps = np.stack([pool(visible[j:min(stop, j + group)], probe)
                         for j in range(start, stop, group)])
        scores.append(float(np.max(iq @ reps.T) / math.sqrt(ik.shape[1])))
    forced = {0} | set(range(max(0, len(scores) - local), len(scores)))
    if len(forced) > budget:
        raise ValueError("budget cannot fit forced blocks")
    ranked = sorted((b for b in range(len(scores)) if b not in forced),
                    key=lambda b: (-scores[b], b))
    blocks = sorted(forced | set(ranked[:budget - len(forced)]))
    ids = [j for b in blocks for j in range(b * block, min((b + 1) * block, position + 1))]
    return np.array(ids), blocks, np.array(scores)


def read(q, k, v, ids):
    """Gather visible original rows before computing attention."""
    if (not len(ids) or len(set(ids)) != len(ids) or
            min(ids) < 0 or max(ids) >= len(k) or len(k) != len(v)):
        raise ValueError("unique, visible row indices required")
    logits = q @ k[ids].T / math.sqrt(k.shape[1])
    return softmax(logits) @ v[ids]


def demo():
    # Two tokens per block, one summary. Last block is only half visible.
    ik = np.array([0, 0, 4, 2, 0, 0, 1, 900.], dtype=float)[:, None]
    iq, probe = np.ones((1, 1)), np.zeros(1)
    ids, blocks, scores = select(iq, ik, probe, 6, block=2, group=2, budget=3)
    print("scores", scores, "blocks", blocks, "positions", ids)
    c = np.zeros((8, 3))
    c[:, -1] = [1, 2, 3, 4, 50, 60, 5, 900]
    q, k, v = main_qkv(np.array([[1., 0., 0.]]), c, 6, rotary=2)
    print("selected", read(q, k, v, ids).item(), "full", read(q, k, v, range(7)).item())
    print("main payload (bytes per layer, 4096 tokens, two bytes per entry)", 4096 * 256 * 2)


if __name__ == "__main__":
    demo()
