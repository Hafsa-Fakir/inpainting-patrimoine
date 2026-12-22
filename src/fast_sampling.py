"""Échantillonnage PixelCNN avec cache : mêmes logits que CondGatedPixelCNN.sample, sans recalcul."""
import torch, torch.nn.functional as F

@torch.no_grad()
def sample_cached(self, codes, lmask, temperature=1.0, top_k=None, record=None):
    known = ~lmask[:, 0].bool()
    codes = torch.where(known, codes, torch.zeros_like(codes))
    B, H, W = codes.shape; ch = self.emb.embedding_dim; L = self.layers
    c = self.condition(codes, lmask)
    cv = [l.cond_v(c) for l in L]; chh = [l.cond_h(c) for l in L]
    kv = [l.v_conv.kernel_size[0] // 2 for l in L]; kh = [l.h_conv.kernel_size[1] // 2 for l in L]
    wv = [(l.v_conv.weight * l.v_conv.wmask)[:, :, :p + 1] for l, p in zip(L, kv)]
    wh = [(l.h_conv.weight * l.h_conv.wmask)[:, :, 0, :p + 1].flatten(1) for l, p in zip(L, kh)]
    lin = lambda conv, x: F.linear(x, conv.weight[:, :, 0, 0], conv.bias)
    vb = [codes.new_zeros((B, ch, H + p, W), dtype=torch.float32) for p in kv]  # p lignes nulles en haut
    unk = lmask[:, 0].any(0); last = int(unk.any(1).nonzero().max()) if unk.any() else -1
    vraw = [None] * len(L)
    for i in range(last + 1):
        if i:   # pile verticale : ligne i-1, désormais complète
            x = self.emb(codes[:, i - 1]).transpose(1, 2)
            for n, l in enumerate(L):
                p = kv[n]; vb[n][:, :, i - 1 + p] = x
                vraw[n] = F.conv2d(vb[n][:, :, i - 1:i + p], wv[n], l.v_conv.bias, padding=(0, p))
                x = l.gate(vraw[n] + cv[n][:, :, i - 1:i])[:, :, 0]
        if not unk[i].any(): continue
        side = [((l.v_to_h(vraw[n]) if i else l.v_to_h.bias.view(1, -1, 1, 1)) + chh[n][:, :, i:i + 1])[:, :, 0]
                for n, l in enumerate(L)]
        hb = [torch.zeros(B, ch, W + p, device=c.device) for p in kh]
        for j in range(int(unk[i].nonzero().max()) + 1):
            h = None
            for n, l in enumerate(L):
                p = kh[n]
                if n: hb[n][:, :, j + p] = h
                out = lin(l.h_out, l.gate(F.linear(hb[n][:, :, j:j + p + 1].flatten(1), wh[n], l.h_conv.bias) + side[n][:, :, j]))
                h = out + h if l.residual else out
            if unk[i, j]:
                logits = self.head(h[:, :, None, None])[:, :, 0, 0]
                if record is not None: record[(i, j)] = logits
                logits = logits / max(temperature, 1e-4)
                if top_k:
                    kth = logits.topk(top_k, 1).values[:, -1:]; logits = logits.masked_fill(logits < kth, float("-inf"))
                new = torch.multinomial(F.softmax(logits, 1), 1)[:, 0]
                codes[:, i, j] = torch.where(known[:, i, j], codes[:, i, j], new)
            hb[0][:, :, j + kh[0]] = self.emb(codes[:, i, j])
    return codes
