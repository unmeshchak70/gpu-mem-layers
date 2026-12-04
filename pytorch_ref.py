import torch

WIDTH = 512 # values per row


def synthetic_rows(ids, width=WIDTH):
    r = ids.long()[..., None]
    c = torch.arange(width, device=ids.device)
    return (((r * 2654435761 + c * 40503) & 1023).float() / 1024 - 0.5).half()


def materialize_table(n_rows, width=WIDTH, device="cpu"):
    return synthetic_rows(torch.arange(n_rows, device=device), width)


def weighted_gather(ids, w, V=None, width=WIDTH, chunk_rows=1 << 16):
    lead, k = ids.shape[:-1], ids.shape[-1]
    if V is not None:
        width = V.shape[-1]
    ids2 = ids.reshape(-1, k)
    w2 = w.reshape(-1, k).float()
    out = torch.empty(ids2.shape[0], width, dtype=torch.float32, device=ids.device)
    step = max(1, chunk_rows // k)
    for s in range(0, ids2.shape[0], step):
        idx = ids2[s:s + step]
        rows = V[idx] if V is not None else synthetic_rows(idx, width)
        out[s:s + step] = (w2[s:s + step, :, None] * rows.float()).sum(1)
    return out.reshape(*lead, width)


def pkm_select(q, C1, C2, k):
    n = C1.shape[1]
    q1, q2 = q.chunk(2, dim=-1)
    s1 = torch.einsum('thd,hnd->thn', q1, C1).float()
    s2 = torch.einsum('thd,hnd->thn', q2, C2).float()
    v1, i1 = s1.topk(k, -1)
    v2, i2 = s2.topk(k, -1)
    cand = (v1[..., :, None] + v2[..., None, :]).flatten(-2)  # [T,h,k*k]
    sc, flat = cand.topk(k, -1)
    ids = i1.gather(-1, flat // k) * n + i2.gather(-1, flat % k)
    w = sc.softmax(-1)
    return ids, w


def pkm_lookup(q, C1, C2, V, k):
    ids, w = pkm_select(q, C1, C2, k)
    return weighted_gather(ids, w, V), ids, w
