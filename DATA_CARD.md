# Data card

All audio is used at 8 kHz, mono. Training and validation data come from public corpora. The test set was designed and built for this project from real recordings that are not part of any machine-learning dataset.

## Training and validation

| | Source | License | Contents |
|---|---|---|---|
| Training speech | LibriSpeech `train-clean-100` (https://www.openslr.org/12) | CC BY 4.0 | 251 speakers, 27,269 utterances, 99.5 h (utterances shorter than 4 s dropped) |
| Validation speech | LibriSpeech `dev-clean` | CC BY 4.0 | 40 speakers, 1,940 utterances, 4.8 h; no speaker overlap with training |
| Noise | DEMAND, 16 kHz version, channel 1 (https://zenodo.org/records/1227121) | CC BY-SA 3.0 | 8 environments: DKITCHEN, DLIVING, OMEETING, OOFFICE, PCAFETER, PSTATION, STRAFFIC, TBUS; last 60 s of each held out for validation, the rest (240 s each) for training |

**Training mixtures** are created on the fly (`data.py`): two random speakers, random 4 s crops, level difference uniform in ±5 dB, overall level uniform in −35 to −15 dBFS, peak at most 0.99. With augmentation, each mixture independently gets (p = 0.5) synthetic room echo (exponentially decaying noise impulse response, RT60 uniform 0.2–0.6 s, direct-to-reverberant ratio 0–10 dB, same RT60 for both speakers) and (p = 0.5) DEMAND noise at SNR uniform 5–20 dB relative to both voices combined. Targets are the two (echoed) voices without noise.

**Validation sets** (fixed seeds): 300 clean mixtures and 300 mixtures with both echo and noise, from `dev-clean` speakers and the held-out noise.

## Test set

Built by `fetch_test_sources.py` (download, mono 8 kHz conversion, trimming) and `build_testset.py` (mixing). Because some sources are not public domain, the audio is not redistributed: the two scripts rebuild the identical test set from the links below.

### Speech: 8 speakers, 4 women and 4 men

Clean recordings of one person speaking alone: prepared addresses and speeches, not read books. The first 30 s of every file is skipped.

| Speaker | Gender | Recording | Source | License | Length |
|---|---|---|---|---|---|
| Michelle Obama | F | Weekly address, 10 May 2014 | https://obamawhitehouse.archives.gov/WeeklyAddress/2014/051014-LWRFRC/051014_WeeklyAddress.mp3 | public domain | 305 s |
| Jill Biden | F | 2020 DNC speech, 18 Aug 2020, from a classroom, no audience | https://www.pbs.org/video/jill-bidens-full-speech-2020-dnc-night-2-mlxikh | convention pool feed via PBS (not public domain) | 609 s |
| Melania Trump | F | White House announcement, 10 Oct 2025 | https://www.youtube.com/watch?v=oyNxhDTe2tk | public domain (US federal work) | 348 s |
| Nikki Haley | F | 2020 RNC speech, 24 Aug 2020, empty Mellon Auditorium | https://www.pbs.org/video/nikki-haleys-full-speech-2020-rnc-night-1-jgo77z/ | convention pool feed via PBS (not public domain) | 567 s |
| Barack Obama | M | Weekly address, 24 Jan 2009 | https://obamawhitehouse.archives.gov/videos/2009/January/20090124_WeeklyAddress.mp3 | public domain | 289 s |
| Joe Biden | M | Weekly address as Vice President, 29 Oct 2016 | https://obamawhitehouse.archives.gov/videos/2016/October/20161029_VPOTUS_Weekly_Address.mp3 | public domain | 323 s |
| Donald Trump | M | Farewell address, 19 Jan 2021, Blue Room, no audience | https://www.youtube.com/watch?v=6h5_d3DUdR4 | public domain (US federal work) | 1187 s |
| Tim Scott | M | 2020 RNC speech, 24 Aug 2020, empty Mellon Auditorium | https://www.pbs.org/video/sen-tim-scotts-full-speech-2020-rnc-night-1-altqav/ | convention pool feed via PBS (not public domain) | 707 s |

### Room impulse responses: 3 real spaces, 2 source positions each (OpenAIR)

| Space | Positions | Source | License | Length |
|---|---|---|---|---|
| Arthur Sykes Rymer Auditorium, University of York | stage centre and stage right corner, same receiver (12.9 m and 13.5 m) | https://webfiles.york.ac.uk/OPENAIR/IRs/arthur-sykes-rymer-auditorium-university-york/ (B-format, W channel) | CC BY 4.0 | 1.5 s |
| York Guildhall Council Chamber | councillor seating north and south, same receiver (6.0 m) | https://webfiles.york.ac.uk/OPENAIR/IRs/york-guildhall-council-chamber/ (B-format, W channel) | CC BY 4.0 | 5 s |
| St Matthew's Church, Walsall | sources s1 and s2, same receiver r1 | https://webfiles.york.ac.uk/OPENAIR/IRs/st-matthews-church-walsall/ (mono) | CC BY 4.0 | 3 s |

Each response is trimmed to start at its direct sound. These spaces are far more reverberant and distant than the synthetic training rooms (RT60 at most 0.6 s).

### Noise and crowd murmur (Freesound, high-quality MP3 previews)

| Tier | Name | Recording | Source | License | Used |
|---|---|---|---|---|---|
| noise | rain | rain from a window ledge at night | https://freesound.org/s/430824 | CC BY 4.0 (Erbsland-Music) | 600 s |
| noise | fan | air-conditioning fan drone | https://freesound.org/s/260681 | CC BY 4.0 (VlatkoBlazek) | 301 s |
| noise | vacuum | robot vacuum cleaner in a small room | https://freesound.org/s/325177 | CC BY 4.0 (dobroide) | 185 s |
| noise | aircon | closet air-conditioning unit | https://freesound.org/s/240287 | CC BY 4.0 (Otterbahn) | 10–125 s |
| murmur | conference | conference break crowd in a hotel lobby | https://freesound.org/s/136977 | CC BY 3.0 (Audionautics) | 407 s |
| murmur | hall_event | event crowd in a large London hall | https://freesound.org/s/32378 | CC0 (Walter_Odington) | 364 s |
| murmur | wedding | wedding party, several hundred people | https://freesound.org/s/180929 | CC0 (toonothing) | 65 s |
| murmur | pub | busy British pub, daytime | https://freesound.org/s/250192 | CC BY 4.0 | about 3 min |

The environmental noise types (rain, fan, vacuum, air conditioning) do not occur among the training environments. Crowd murmur is closest to DEMAND's PCAFETER (cafeteria), the only training environment with background talkers. Murmur recordings were selected to contain no music.

### Composition

- 4 s clips at 8 kHz, scaled to −25 dBFS (peak at most 0.99).
- Every one of the 28 speaker pairs is mixed 8 times: 4 times at a 0 dB level difference and 4 times at 5 dB, alternating which speaker is louder. This gives 224 pairings: 48 woman–woman, 48 man–man and 128 mixed. Speech chunks are 4 s windows that are at least 80% active speech.
- Each pairing is written in four tiers, from the same two speech chunks, so the tiers differ only in condition:

| Tier | Mixture | Reference per speaker | Clips |
|---|---|---|---|
| `1_clean` | the two voices | clean voice | 224 |
| `2_room` | each voice convolved with a response of the same room, from two different positions; rooms used in turn | voice with its room echo | 224 |
| `3_noise` | the two voices + environmental noise at 5, 10, 15 or 20 dB SNR (relative to both voices combined); each noise used 14 times at each SNR, and each SNR used equally often at both loudness gaps | clean voice | 224 |
| `4_murmur` | the two voices + crowd murmur, as for `3_noise`, at the same SNR as the matching `3_noise` clip | clean voice | 224 |

Total: 896 test mixtures. Per-clip details (speakers, start times, gap, room, noise, SNR) are in `data/testset/metadata.csv`; usable speech per speaker is in `data/testset/speakers.csv`.

### Known limitations

- Nikki Haley and Tim Scott were recorded in the same large empty auditorium, so their "clean" speech carries some room sound. On the clean tier, Tim Scott is the lowest-scoring speaker for all three models and Nikki Haley is among the three lowest. Michelle Obama, recorded in a studio, also scores low, so the recording room is at most part of the explanation.
- Freesound audio comes from the MP3 previews (about 128 kbps). At 8 kHz this has no audible effect.
- The test set has 8 American English speakers, all public figures giving prepared speeches. Results describe these speakers and conditions, not English speech in general.
