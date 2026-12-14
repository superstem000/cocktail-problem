import torch


def si_sdr(est, ref, eps=1e-8):
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    scale = (est * ref).sum(dim=-1, keepdim=True) / (ref.pow(2).sum(dim=-1, keepdim=True) + eps)
    target = scale * ref
    error = est - target
    return 10 * torch.log10(target.pow(2).sum(dim=-1) / (error.pow(2).sum(dim=-1) + eps) + eps)


def pit_si_sdr(est, ref):
    same = (si_sdr(est[:, 0], ref[:, 0]) + si_sdr(est[:, 1], ref[:, 1])) / 2
    swap = (si_sdr(est[:, 0], ref[:, 1]) + si_sdr(est[:, 1], ref[:, 0])) / 2
    return torch.maximum(same, swap)
