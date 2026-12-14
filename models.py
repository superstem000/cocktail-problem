import torch
import torch.nn as nn
import torch.nn.functional as F


class BLSTMMasker(nn.Module):
    def __init__(self, n_fft=256, hop=64, hidden=256, layers=2):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.bins = n_fft // 2 + 1
        self.register_buffer("window", torch.hann_window(n_fft))
        self.lstm = nn.LSTM(self.bins, hidden, layers, batch_first=True, bidirectional=True)
        self.mask = nn.Linear(2 * hidden, 2 * self.bins)

    def forward(self, mix):
        batch, length = mix.shape
        spec = torch.stft(mix, self.n_fft, self.hop, window=self.window, return_complex=True)
        frames = spec.shape[-1]

        feat = torch.log(spec.abs() + 1e-6).transpose(1, 2)
        feat = (feat - feat.mean(dim=(1, 2), keepdim=True)) / (feat.std(dim=(1, 2), keepdim=True) + 1e-6)

        out, _ = self.lstm(feat)
        masks = torch.sigmoid(self.mask(out))
        masks = masks.view(batch, frames, 2, self.bins).permute(0, 2, 3, 1)

        est_spec = masks * spec.unsqueeze(1)
        est_spec = est_spec.reshape(batch * 2, self.bins, frames)
        est = torch.istft(est_spec, self.n_fft, self.hop, window=self.window, length=length)
        return est.view(batch, 2, length)


class ConvBlock(nn.Module):
    def __init__(self, B, H, P, dilation, residual):
        super().__init__()
        self.conv_in = nn.Conv1d(B, H, 1)
        self.prelu1 = nn.PReLU()
        self.norm1 = nn.GroupNorm(1, H, eps=1e-8)
        self.dconv = nn.Conv1d(H, H, P, dilation=dilation, padding=dilation * (P - 1) // 2, groups=H)
        self.prelu2 = nn.PReLU()
        self.norm2 = nn.GroupNorm(1, H, eps=1e-8)
        self.res_out = nn.Conv1d(H, B, 1) if residual else None
        self.skip_out = nn.Conv1d(H, B, 1)

    def forward(self, x):
        y = self.norm1(self.prelu1(self.conv_in(x)))
        y = self.norm2(self.prelu2(self.dconv(y)))
        if self.res_out is None:
            return x, self.skip_out(y)
        return x + self.res_out(y), self.skip_out(y)


class ConvTasNet(nn.Module):
    def __init__(self, N=256, L=16, B=128, H=256, P=3, X=8, R=3):
        super().__init__()
        self.N = N
        self.L = L
        self.stride = L // 2
        self.encoder = nn.Conv1d(1, N, L, stride=self.stride, bias=False)
        self.norm = nn.GroupNorm(1, N, eps=1e-8)
        self.bottleneck = nn.Conv1d(N, B, 1)
        dilations = [2 ** x for r in range(R) for x in range(X)]
        last = len(dilations) - 1
        self.blocks = nn.ModuleList([ConvBlock(B, H, P, d, i != last) for i, d in enumerate(dilations)])
        self.mask_prelu = nn.PReLU()
        self.mask_conv = nn.Conv1d(B, 2 * N, 1)
        self.decoder = nn.ConvTranspose1d(N, 1, L, stride=self.stride, bias=False)

    def forward(self, mix):
        batch, length = mix.shape
        if length < self.L:
            pad = self.L - length
        else:
            pad = (self.stride - (length - self.L) % self.stride) % self.stride
        x = F.pad(mix, (0, pad)).unsqueeze(1)

        w = torch.relu(self.encoder(x))
        y = self.bottleneck(self.norm(w))
        skip_sum = 0
        for block in self.blocks:
            y, skip = block(y)
            skip_sum = skip_sum + skip

        masks = torch.sigmoid(self.mask_conv(self.mask_prelu(skip_sum)))
        masks = masks.view(batch, 2, self.N, -1)
        est = self.decoder((masks * w.unsqueeze(1)).reshape(batch * 2, self.N, -1))
        return est.view(batch, 2, -1)[..., :length]


def build_model(name):
    if name == "blstm":
        return BLSTMMasker()
    if name == "convtasnet":
        return ConvTasNet()
    raise ValueError(f"unknown model {name}")
