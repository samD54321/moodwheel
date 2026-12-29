# Moodwheel

Places songs on [Russell's circle of emotion](https://en.wikipedia.org/wiki/Emotion_classification#Circumplex_model) from their sound, and lets you explore them in a local music player.

![Clicking a mood on the colour wheel, finding songs similar to the one playing, then scrubbing through a song as its dot moves from melancholy to tense](docs/moodwheel.gif)

*Shown with the DEAM and PMEmo songs loaded, plus a track from Nine Inch Nails' "Ghosts I–IV". No songs are included, so your wheel starts empty.*

Each song gets two scores from 1 to 9: **valence** (sad to happy) and **arousal** (quiet to energetic). Direction from the centre gives the mood, distance gives its strength.

- **Click the wheel** to play the 40 songs closest to that feeling.
- **Drift** between two moods with a playlist that moves gradually from one to the other, each song fading into the next.
- **Find similar songs.** Press "Find similar" on the song that's playing to get 40 that sound like it, leaning towards the same mood.
- **Move a song that feels wrong.** Drag its dot, or press "Feels wrong? Move it". It stays where you put it, and the other songs shift a little towards your taste with each one you move.
- **Add your own songs, or a whole folder.** They are scored across their whole length and stay on your computer.

## Setup

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org/). An Apple Silicon Mac is what this was built on; an NVIDIA GPU is used if PyTorch can see one, though that is untested. Anything else runs on the CPU, which is slower.

```bash
git clone https://github.com/samD54321/moodwheel && cd moodwheel
uv sync
uv run python app/server.py        # then open http://localhost:8765
```

The player starts empty: drop in some songs. The first one downloads MERT-v2 (about 2.5 GB), which includes its own model code, pinned here to a fixed revision.

To score files without the app:

```bash
uv run python app/predict.py song.mp3
```

## How it works

Audio → frozen [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) (632M parameters) → average over time of one layer per score → ridge regression. Only the last step is trained here. Energetic songs also get a second valence score, trained on DEAM plus MERGE's energetic clips, which is blended in the more energetic the song sounds. The model hears up to 6 minutes at once. Because the last step is linear, the same score splits into one value per second, which draws the energy graph under the player.

### Training details

| Dataset | What's in it | What it teaches | In the published model |
|---|---|---|---|
| DEAM | 1,802 songs, mostly by lesser-known artists | The basics | Yes |
| MERGE | 3,554 30-second clips across all moods | What angry music sounds like | Yes, its 1,790 energetic clips |
| PMEmo | 794 pop choruses, 767 of them rated | How pop music feels | No, [it didn't clearly help](#does-adding-pmemo-help) |

- **Ratings:** DEAM's 1,802 songs, each rated from 1 to 9 for valence and arousal by about 10 people. The model learns the average.
- **Input:** the middle 45 seconds of each song, mono, 24 kHz. Most DEAM songs are 45-second clips; 58 are full songs.
- **Features:** the average over time of MERT-v2's hidden states, 1,024 numbers per layer. Valence reads layer 23 and arousal layer 6 (counting from 0, of 24), picked by 5-fold cross-validation.
- **Trained part:** each number is standardised, then ridge regression, with its strength also picked by cross-validation. That is about 1,000 weights per score, and it trains in seconds on a laptop.
- **Angry songs:** DEAM has only 57 energetic songs that people rated negative. A second valence score also trains on the 1,790 energetic songs in MERGE, at 0.3 of the weight each, and is faded in as a song's predicted arousal goes from 4.5 to 6. MERGE's scores come from mood tags, not from listeners rating each clip, so it is only used for training. Its quiet songs, and its arousal scores, made results worse and are left out.
- **Testing:** 5 folds, so every score below is for songs the model did not train on. Choosing the layer inside each fold as well gives 0.68 / 0.80, the numbers in the table. Songs by one artist can land in both training and test, but that barely matters: on the 793 songs whose artist is known, keeping each artist on one side leaves valence at 0.675 and moves arousal from 0.772 to 0.765 (`src/check_artists.py`).

## Results

R², on songs the model was not trained on. 1.0 is perfect; 0 is no better than always guessing the average.

| Test | Songs | Valence | Arousal |
|---|---|---|---|
| DEAM, 5-fold | 1,802 | 0.68 | 0.80 |
| PMEmo, never trained on | 767 | 0.56 | 0.61 |
| DEAM's full-length songs only | 58 | 0.52 | 0.58 |

These are for the published model, trained on DEAM plus MERGE's energetic songs. Trained on DEAM alone, valence is 0.68 on DEAM, 0.45 on PMEmo and 0.46 on full songs.

On [Music2Emo](https://github.com/AMAAI-Lab/Music2Emotion)'s own DEAM split, with the original labels, this method scores 0.60 / 0.64 against their published 0.52 / 0.62. DEAM has no agreed test split, so this is not a general state-of-the-art claim, and the credit belongs mostly to MERT-v2.

### Does adding PMEmo help?

Mostly on PMEmo's own kind of songs, so the published model leaves it out. You can still train that version (below).

| Test | Published | With PMEmo |
|---|---|---|
| PMEmo, held out, valence / arousal R² | 0.56 / 0.61 | **0.65 / 0.75** |
| DEAM, valence / arousal R² | 0.68 / 0.80 | 0.67 / 0.80 |
| DEAM's full-length songs, valence / arousal R² | 0.52 / 0.58 | 0.52 / 0.58 |
| DEAM's 57 angry songs placed on the happy side | **14%** | 19% |

The gain on PMEmo is probably flattering, since those tests share its listeners and its kind of clips. On 3,373 MERGE clips, with MERGE left out of training for both, PMEmo moves the correlation for valence from 0.526 to 0.538 and leaves arousal at 0.64 (`src/check_pmemo_helps.py`). The angry-song difference is only about 3 songs and could be chance.

### Where it goes wrong

- **Angry songs sound too happy to it.** Of DEAM's 57 energetic songs that listeners rated negative, it puts 14% on the happy side (26% before MERGE), with an average error of 0.74 points (0.88 before). That gain may be slightly flattering, because the way MERGE is used was chosen on DEAM. On PMEmo's 13 such songs the error fell only from 1.15 to 1.07, and more of them crossed to the happy side.
- **Full songs are harder than clips**, as the table shows.
- **"Unclear" means the model can't tell**, not that the song is neutral. Only 20% of the songs it calls unclear were rated neutral by listeners. Opeth's "Windowpane" is one: its quiet parts lean melancholy and its loud parts tense, and they cancel out.
- **Inside a song, only energy is shown.** Changes in valence did not match listeners' second-by-second ratings, so the app keeps valence fixed at the song's average. Energy follows listeners well across full songs (median correlation 0.75 on 58) but only loosely inside 45-second clips (0.30 on 150), where it moves more than their ratings do (`src/check_curve.py`).
- **It hears sound, not meaning.** "American Idiot" comes out as very excited.
- Ratings are averages from particular groups of listeners. Your own reaction may differ.

### Finding similar songs

Each song's sound is the average over time of MERT-v2's layers 5, 8 and 20, compared by cosine similarity, minus a small penalty for a different mood. To check it, we asked how often an artist's other songs come up, among 2,596 songs. Settings were picked on half of the artists and scored on the other half:

| Ranked by | Another song by the artist comes first | One in the top 10 |
|---|---|---|
| Chance | 0.2% | 3% |
| Mood alone | 3% | 12% |
| Sound, with a little mood (the app) | **41%** | **67%** |

Sharing an artist is only a stand-in for sounding alike; no listeners judged the matches (`src/check_similar.py`).

### Learning one person's taste

Listeners disagree about valence, so the app learns from the songs you move. Simulated on 47 DEAM listeners who each correct songs that look wrong to them, then tested on their other songs, 20 corrections lower the average error by 0.09 for valence (helps 68% of listeners) and 0.20 for arousal (helps 79%). With 3 corrections the change is small. It is deliberately cautious: stronger settings helped some people more but made it clearly worse for others (`src/check_corrections.py`).

### What didn't help

Weighting rare moods more, stretching predictions away from the middle, adding lyrics (+0.004 valence, within noise), fine-tuning MERT-v1-330M's top layers, and LoRA on MERT-v2 (one setting tried), averaging in other music models, hand-made harmony and timbre features, a curved model instead of a straight-line one, and correcting for each listener's rating habits. Valence is at 0.68 where disagreement between listeners caps any model near 0.80.

## Check your copy of DEAM

In the copy of DEAM used here, song-level valence and arousal are **swapped for the 744 songs with ids up to 1000**. For those songs, static "valence" correlates 0.96 with the per-second *arousal* ratings and only 0.58 with per-second valence; the other songs behave normally.

This is probably in the official file, not just some copies: all 19 copies of the ratings file we found on GitHub, the oldest from 2018, have the same scores for these songs, and 17 are byte-for-byte identical (git blob `496b4c5`). We could not compare with the official download, because the site was offline in December 2026.

The song-level scores look like the wrong ones, not the per-second ratings. A model trained only on songs 1001-2000 (`src/swap_blind_test.py`) agrees with the exchanged scores for 89% of the 150 songs where the two columns differ by 1.5 or more.

`src/make_labels.py` tests each block of songs and fixes it if needed. The problem was noticed earlier by [EmirC356/CS415-Project](https://github.com/EmirC356/CS415-Project). Scores on corrected labels can't be compared with papers that used the swapped ones.

## Train it yourself

The datasets are not included. Get [DEAM](https://cvml.unige.ch/databases/DEAM/) (the official site was offline in December 2026; copies exist elsewhere) and unpack it so that `data/raw/deam/DEAM_audio/MEMD_audio/` and `data/raw/deam/DEAM_Annotations/` exist.

```bash
uv run python src/make_labels.py                  # ratings, with the swap corrected
uv run python src/mert2_features.py data/raw/deam/DEAM_audio/MEMD_audio data/features/mert2fs.npz
uv run python src/train_final.py                  # DEAM only
uv run python src/song_tags.py && uv run python app/build_library.py   # DEAM songs in the app
```

To add the angry songs, unpack [MERGE](https://zenodo.org/records/13939205) (`MERGE_Audio_Complete.zip`, 1.2 GB) into `data/raw/merge/`:

```bash
uv run python src/merge_features.py
uv run python src/train_merge.py                  # the published model
```

Optional, with [PMEmo](https://github.com/HuiZhangDB/PMEmo) unpacked to `data/raw/pmemo/PMEmo2019/`:

```bash
uv run python src/mert2_features.py data/raw/pmemo/PMEmo2019/chorus data/features/pmemo_mert2fs.npz
uv run python src/train_combined.py               # the app uses this model if it exists
```

To include DEAM and PMEmo songs in "Find similar", and make them move as they play:

```bash
uv run python src/build_sound.py
uv run python src/library_curves.py               # about an hour on a laptop; carries on where it stopped
```

To test the server's saving, moving and access rules, without the model or your own songs: `uv run python tests/test_server.py`.

The other files in `src/` are the experiments behind the numbers above; each says what it does in its first line. Some need extra inputs. `notebooks/` has the Colab fine-tuning runs.

## Showing it to someone

`uv run python app/server.py --remote` also serves a play-only version on port 8766, for a tunnel such as `cloudflared tunnel --url http://127.0.0.1:8766`. Anyone with the link can stream every song in your library, so mind the copyright.

## Licence and credits

Code: MIT. Trained weights in `models/`: CC BY-NC 4.0, **non-commercial only**, as are MERT-v2's weights. No audio or ratings are included.

- MERT-v2 by m-a-p
- DEAM: Aljanaki, Yang and Soleymani, *Developing a benchmark for emotional analysis of music*, PLOS ONE, 2017
- PMEmo: Zhang et al., *The PMEmo Dataset for Music Emotion Recognition*, ICMR 2018
- MERGE: Louro et al., [*MERGE: A Bimodal Dataset for Static Music Emotion Recognition*](https://arxiv.org/abs/2407.06060), 2024, CC BY-NC 4.0
- Russell, *A circumplex model of affect*, 1980
