Mean SI-SDRi in dB [95% bootstrap CI]. SI-SDRi is the improvement over the unprocessed mixture, so the mixture itself scores 0.

| System | Val clean | Val noisy | Test (all) | Test 1_clean | Test 2_room | Test 3_noise | Test 4_murmur |
|---|---|---|---|---|---|---|---|
| BLSTM (baseline) | 8.08 [7.63, 8.53] | 4.97 [4.58, 5.36] | 4.49 [4.21, 4.79] | 7.17 [6.62, 7.73] | 2.15 [1.75, 2.56] | 3.78 [3.18, 4.39] | 4.85 [4.34, 5.37] |
| Conv-TasNet | 9.83 [9.46, 10.21] | 5.47 [5.17, 5.78] | 4.50 [4.23, 4.77] | 7.54 [7.06, 8.00] | 0.98 [0.77, 1.19] | 4.29 [3.73, 4.85] | 5.19 [4.72, 5.63] |
| Conv-TasNet + aug | 8.65 [8.31, 8.98] | 6.85 [6.54, 7.16] | 4.27 [4.02, 4.52] | 6.01 [5.49, 6.51] | 1.78 [1.50, 2.06] | 4.28 [3.75, 4.82] | 5.02 [4.55, 5.45] |
| Ideal ratio mask (oracle) | 12.56 [12.34, 12.78] | 9.85 [9.65, 10.04] | 10.48 [10.34, 10.62] | 12.20 [12.02, 12.39] | 10.50 [10.24, 10.77] | 9.63 [9.38, 9.89] | 9.58 [9.32, 9.83] |

Test SI-SDRi by condition, dB [95% bootstrap CI]

| System | gap 0 dB | gap 5 dB | FF | FM | MM | room auditorium | room chamber | room church | aircon | conference | fan | hall_event | pub | rain | vacuum | wedding |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BLSTM (baseline) | 4.46 [4.06, 4.85] | 4.52 [4.10, 4.94] | 2.16 [1.58, 2.74] | 5.26 [4.91, 5.66] | 4.75 [4.22, 5.27] | 3.55 [2.78, 4.32] | 1.73 [1.21, 2.23] | 1.16 [0.60, 1.72] | 4.09 [2.83, 5.20] | 4.74 [3.73, 5.75] | 2.38 [1.01, 3.75] | 5.03 [3.87, 6.14] | 4.50 [3.56, 5.45] | 3.20 [2.06, 4.41] | 5.47 [4.56, 6.33] | 5.14 [4.18, 6.12] |
| Conv-TasNet | 4.62 [4.24, 4.99] | 4.39 [4.03, 4.77] | 3.31 [2.75, 3.87] | 4.85 [4.50, 5.22] | 4.75 [4.16, 5.38] | 1.13 [0.80, 1.49] | 0.20 [0.04, 0.41] | 1.61 [1.23, 2.04] | 4.65 [3.57, 5.72] | 4.80 [3.82, 5.72] | 2.67 [1.32, 4.03] | 5.48 [4.52, 6.44] | 5.18 [4.38, 6.03] | 4.54 [3.65, 5.50] | 5.31 [4.34, 6.23] | 5.32 [4.47, 6.16] |
| Conv-TasNet + aug | 4.31 [3.96, 4.66] | 4.24 [3.90, 4.58] | 2.19 [1.71, 2.65] | 4.79 [4.47, 5.11] | 4.97 [4.47, 5.51] | 2.13 [1.61, 2.67] | 1.15 [0.82, 1.47] | 2.05 [1.57, 2.59] | 5.60 [4.65, 6.52] | 4.96 [4.09, 5.84] | 2.06 [0.79, 3.36] | 5.32 [4.42, 6.23] | 4.68 [3.74, 5.57] | 4.26 [3.30, 5.21] | 5.20 [4.36, 5.94] | 5.11 [4.32, 5.87] |
| Ideal ratio mask (oracle) | 10.40 [10.21, 10.59] | 10.55 [10.35, 10.74] | 10.73 [10.41, 11.06] | 10.57 [10.38, 10.76] | 9.99 [9.74, 10.25] | 12.01 [11.70, 12.33] | 10.51 [10.19, 10.81] | 8.96 [8.57, 9.39] | 9.74 [9.26, 10.19] | 9.55 [9.09, 10.03] | 9.68 [9.21, 10.16] | 9.71 [9.24, 10.18] | 9.49 [9.01, 9.97] | 9.55 [9.06, 10.02] | 9.56 [9.02, 10.11] | 9.55 [9.01, 10.14] |

Test SI-SDRi by noise type and SNR, dB [95% bootstrap CI]

| System | 3_noise 5 dB | 3_noise 10 dB | 3_noise 15 dB | 3_noise 20 dB | 4_murmur 5 dB | 4_murmur 10 dB | 4_murmur 15 dB | 4_murmur 20 dB |
|---|---|---|---|---|---|---|---|---|
| BLSTM (baseline) | 1.13 [0.28, 2.02] | 3.07 [1.82, 4.37] | 4.89 [3.75, 6.03] | 6.05 [4.89, 7.14] | 2.41 [1.67, 3.14] | 5.08 [4.23, 5.91] | 5.57 [4.50, 6.58] | 6.34 [5.18, 7.50] |
| Conv-TasNet | 1.03 [0.18, 1.81] | 3.35 [2.23, 4.44] | 6.15 [5.34, 6.95] | 6.65 [5.65, 7.63] | 2.35 [1.71, 2.96] | 5.31 [4.57, 5.99] | 6.07 [5.20, 6.93] | 7.04 [6.09, 7.94] |
| Conv-TasNet + aug | 2.31 [1.39, 3.27] | 3.87 [2.76, 4.94] | 5.24 [4.31, 6.18] | 5.69 [4.59, 6.70] | 3.78 [3.13, 4.39] | 5.02 [4.14, 5.89] | 5.48 [4.58, 6.39] | 5.79 [4.77, 6.79] |
| Ideal ratio mask (oracle) | 7.05 [6.93, 7.18] | 9.28 [9.11, 9.46] | 10.70 [10.50, 10.91] | 11.50 [11.14, 11.85] | 6.95 [6.84, 7.05] | 9.21 [9.04, 9.38] | 10.65 [10.44, 10.86] | 11.50 [11.14, 11.88] |

Test 1_clean SI-SDRi by speaker (mean over the clips that include the speaker), dB [95% bootstrap CI]

| System | F_jill_biden | F_melania_trump | F_michelle_obama | F_nikki_haley | M_barack_obama | M_donald_trump | M_joe_biden | M_tim_scott |
|---|---|---|---|---|---|---|---|---|
| BLSTM (baseline) | 6.92 [5.65, 8.16] | 7.40 [6.27, 8.55] | 6.33 [5.31, 7.30] | 6.41 [5.31, 7.48] | 8.55 [7.49, 9.53] | 7.06 [5.86, 8.24] | 9.12 [8.34, 9.88] | 5.56 [4.54, 6.55] |
| Conv-TasNet | 8.92 [8.24, 9.55] | 6.85 [5.68, 7.98] | 6.18 [5.25, 7.04] | 6.39 [5.42, 7.35] | 8.93 [8.06, 9.69] | 7.83 [7.00, 8.63] | 9.75 [9.23, 10.20] | 5.50 [4.49, 6.56] |
| Conv-TasNet + aug | 6.26 [5.15, 7.26] | 5.30 [4.13, 6.53] | 4.99 [4.01, 5.98] | 4.15 [3.12, 5.20] | 7.93 [7.10, 8.68] | 6.72 [5.93, 7.54] | 9.08 [8.66, 9.50] | 3.67 [2.69, 4.64] |
| Ideal ratio mask (oracle) | 12.89 [12.50, 13.27] | 12.54 [12.08, 13.01] | 12.28 [11.94, 12.65] | 11.88 [11.63, 12.16] | 11.55 [11.28, 11.82] | 12.63 [12.29, 12.97] | 12.00 [11.66, 12.33] | 11.82 [11.51, 12.13] |

Paired Wilcoxon signed-rank tests on per-clip SI-SDRi, Holm-corrected across all rows

| Subset | Comparison | n | mean difference (dB) | share of clips better | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|---|---|
| Val clean | Conv-TasNet vs BLSTM (baseline) | 300 | +1.76 | 69% | 9.0e-15 | 1.5e-13 |
| Val clean | Conv-TasNet + aug vs Conv-TasNet | 300 | -1.18 | 9% | 3.1e-36 | 6.5e-35 |
| Val clean | Conv-TasNet + aug vs BLSTM (baseline) | 300 | +0.57 | 51% | 2.8e-01 | 1.0e+00 |
| Val noisy | Conv-TasNet vs BLSTM (baseline) | 300 | +0.50 | 47% | 4.0e-01 | 1.0e+00 |
| Val noisy | Conv-TasNet + aug vs Conv-TasNet | 300 | +1.38 | 83% | 1.1e-31 | 2.2e-30 |
| Val noisy | Conv-TasNet + aug vs BLSTM (baseline) | 300 | +1.88 | 73% | 2.6e-22 | 4.9e-21 |
| Test (all) | Conv-TasNet vs BLSTM (baseline) | 896 | +0.01 | 43% | 9.9e-03 | 1.2e-01 |
| Test (all) | Conv-TasNet + aug vs Conv-TasNet | 896 | -0.23 | 45% | 1.9e-02 | 2.1e-01 |
| Test (all) | Conv-TasNet + aug vs BLSTM (baseline) | 896 | -0.22 | 44% | 6.2e-03 | 8.1e-02 |
| Test 1_clean | Conv-TasNet vs BLSTM (baseline) | 224 | +0.37 | 42% | 6.5e-01 | 1.0e+00 |
| Test 1_clean | Conv-TasNet + aug vs Conv-TasNet | 224 | -1.53 | 16% | 3.1e-22 | 5.5e-21 |
| Test 1_clean | Conv-TasNet + aug vs BLSTM (baseline) | 224 | -1.16 | 27% | 2.1e-07 | 2.9e-06 |
| Test 2_room | Conv-TasNet vs BLSTM (baseline) | 224 | -1.17 | 36% | 3.0e-09 | 4.5e-08 |
| Test 2_room | Conv-TasNet + aug vs Conv-TasNet | 224 | +0.79 | 70% | 6.3e-14 | 1.0e-12 |
| Test 2_room | Conv-TasNet + aug vs BLSTM (baseline) | 224 | -0.38 | 49% | 5.8e-02 | 5.8e-01 |
| Test 3_noise | Conv-TasNet vs BLSTM (baseline) | 224 | +0.51 | 48% | 2.9e-01 | 1.0e+00 |
| Test 3_noise | Conv-TasNet + aug vs Conv-TasNet | 224 | -0.01 | 47% | 9.1e-01 | 1.0e+00 |
| Test 3_noise | Conv-TasNet + aug vs BLSTM (baseline) | 224 | +0.49 | 50% | 9.1e-02 | 8.1e-01 |
| Test 4_murmur | Conv-TasNet vs BLSTM (baseline) | 224 | +0.34 | 45% | 9.4e-01 | 1.0e+00 |
| Test 4_murmur | Conv-TasNet + aug vs Conv-TasNet | 224 | -0.18 | 45% | 3.5e-01 | 1.0e+00 |
| Test 4_murmur | Conv-TasNet + aug vs BLSTM (baseline) | 224 | +0.17 | 52% | 4.7e-01 | 1.0e+00 |

Against the 10 dB target: mean SI-SDRi and share of clips at or above the target

| Subset | BLSTM (baseline) | Conv-TasNet | Conv-TasNet + aug |
|---|---|---|---|
| Val clean | 8.1 dB, 38% of clips | 9.8 dB, 61% of clips | 8.7 dB, 38% of clips |
| Val noisy | 5.0 dB, 4% of clips | 5.5 dB, 2% of clips | 6.9 dB, 10% of clips |
| Test (all) | 4.5 dB, 13% of clips | 4.5 dB, 10% of clips | 4.3 dB, 7% of clips |
| Test 1_clean | 7.2 dB, 32% of clips | 7.5 dB, 29% of clips | 6.0 dB, 17% of clips |
| Test 2_room | 2.2 dB, 0% of clips | 1.0 dB, 0% of clips | 1.8 dB, 0% of clips |
| Test 3_noise | 3.8 dB, 9% of clips | 4.3 dB, 7% of clips | 4.3 dB, 5% of clips |
| Test 4_murmur | 4.9 dB, 9% of clips | 5.2 dB, 7% of clips | 5.0 dB, 4% of clips |

Training compute per run

| Run | Parameters | Batch | Steps | Examples seen | Wall time (min) | ms/step | Best step | Best val clean | Best val noisy |
|---|---|---|---|---|---|---|---|---|---|
| BLSTM (baseline) | 2.50M | 16 | 26000 | 416000 | 92.0 | 213 | 24000 | 8.08 | 4.97 |
| Conv-TasNet | 2.50M | 4 | 29000 | 116000 | 116.0 | 221 | 29000 | 9.83 | 5.47 |
| Conv-TasNet + aug | 2.50M | 4 | 29000 | 116000 | 113.4 | 219 | 27000 | 8.65 | 6.85 |

Learning-rate search (2000-step trials, score = best average of clean and noisy val SI-SDRi)

| Model | Learning rate | Score (dB) | Status | Chosen |
|---|---|---|---|---|
| Conv-TasNet | 3e-05 | 1.48 | ok |  |
| Conv-TasNet | 1e-04 | 2.33 | ok |  |
| Conv-TasNet | 3e-04 | 3.17 | ok |  |
| Conv-TasNet | 1e-03 | 3.20 | ok | yes |
| Conv-TasNet | 3e-03 | 2.62 | ok |  |
| Conv-TasNet | 1e-02 | 0.81 | ok |  |
| Conv-TasNet | 3e-02 | 0.82 | ok |  |
| BLSTM (baseline) | 3e-05 | 2.04 | ok |  |
| BLSTM (baseline) | 1e-04 | 2.71 | ok |  |
| BLSTM (baseline) | 3e-04 | 3.46 | ok |  |
| BLSTM (baseline) | 1e-03 | 3.82 | ok | yes |
| BLSTM (baseline) | 3e-03 | 3.59 | ok |  |
| BLSTM (baseline) | 1e-02 | 2.40 | ok |  |
| BLSTM (baseline) | 3e-02 | 0.36 | ok |  |

STFT settings: ideal-ratio-mask upper bound on validation (BLSTM uses 32 ms / 8 ms)

| window (ms) | hop (ms) | frames per 4 s | ideal mask SI-SDRi clean | ideal mask SI-SDRi noisy |
|---|---|---|---|---|
| 16 | 4 | 1001 | 10.54 | 8.63 |
| 32 | 8 | 501 | 12.56 | 9.85 |
| 64 | 16 | 251 | 13.84 | 10.57 |
| 128 | 32 | 126 | 13.54 | 10.59 |
| 32 | 16 | 251 | 12.39 | 9.72 |
| 64 | 32 | 126 | 13.53 | 10.39 |

