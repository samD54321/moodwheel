`mert2fs_ridge.npz` holds the trained part of the model: for valence and arousal, which MERT-v2 layer to read, a scaler, and ridge weights (plain arrays, about 43 KB).
It was trained on DEAM with corrected labels.

`mert2fs_merge_ridge.npz` is the one the app uses. It adds a second valence score (`loud_*`), trained on DEAM plus the energetic songs in [MERGE](https://zenodo.org/records/13939205) (Louro et al., CC BY-NC 4.0) and faded in for energetic songs.

`sound_scale.npz` holds the average and spread of three MERT-v2 layers over the DEAM and PMEmo songs. "Find similar" uses it to put every song on the same footing.

**Licence: CC BY-NC 4.0, non-commercial use only.** This follows MERT-v2's weights and, as far as we can tell, DEAM's own terms.
