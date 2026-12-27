# Sleep Stage Classification from EEG
 
Classifies 30-second windows of overnight EEG into five sleep stages (W, N1, N2, N3, REM) using a small 1D convolutional network in PyTorch and a single EEG channel.
 
**Status: in progress.** The best model so far reaches a macro F1 of 0.750 and a Cohen's kappa of 0.747 on 5 validation subjects. The test set has not been evaluated yet.
 
## Results (validation)
 
| Run | Change | Macro F1 | Kappa | Accuracy |
|---|---|---|---|---|
| 1 | Baseline CNN, each window normalized separately | 0.691 | 0.681 | 0.76 |
| 2 | Normalize by subject instead of by window | 0.709 | 0.715 | 0.79 |
| 3 | Add the previous and next windows as context | **0.750** | **0.747** | **0.81** |
 
Per-class F1 for run 3:
 
| W | N1 | N2 | N3 | REM |
|---|---|---|---|---|
| 0.87 | 0.38 | 0.84 | 0.85 | 0.81 |
 
- Adding context helped N1 and REM most. N1 recall rose from 0.21 to 0.37, and REM recall from 0.76 to 0.85. N1 precision also rose slightly, from 0.38 to 0.40.
- N1 is still the weakest stage. It is also the rarest, at 377 of 5,455 validation windows.
 
Confusion matrices and notes for every run are in [results_log.md](results_log.md).
 
## Data
 
[Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) from PhysioNet: one night from each of 30 subjects, Fpz-Cz channel, 32,781 windows in total. `preprocess.py` downloads the recordings through MNE, so no data is stored in this repository.
 
Preprocessing:
 
- Trims each night to 30 minutes before the first sleep stage and 30 minutes after the last
- Merges the older stages 3 and 4 into N3, following the AASM standard
- Cuts the signal into 30-second windows and normalizes each subject by their own mean and standard deviation
 
## Method
 
- **Model:** a shared encoder with two convolutional blocks processes the previous, current, and next windows. Their features are joined and passed to a linear classifier (about 5,000 parameters in total). Missing neighbors are filled with zeros.
- **Split by subject:** 20 train, 5 validation, 5 test. No person appears in more than one set, so scores reflect performance on new people.
- **Metrics:** macro F1 and Cohen's kappa, because stages are imbalanced and accuracy can hide poor performance on rare ones.
- **Training:** Adam, learning rate 1e-3, batch size 64, 20 epochs. The epoch with the best validation macro F1 is kept.
 
## Limitations
 
- Validation scores are optimistic, because the same 5 subjects were used to choose the best epoch and compare runs.
- Each run used one random seed and one subject split, so small differences between runs may be noise.
- The model uses the next window and whole-night normalization, so it works on complete recordings, not in real time.
 
## Run it
 
```bash
pip install mne numpy torch scikit-learn
python preprocess.py
python train.py
```
 
## Next steps
 
- [ ] **Regularization:** add dropout and weight decay (AdamW), because the gap between training and validation loss is widening
- [ ] **EOG:** add the horizontal eye-movement channel, aimed at the remaining N2/REM and Wake/REM confusion
- [ ] Repeat the main comparisons across several seeds
- [ ] Evaluate the final model once on the test set
- [ ] Test on the Sleep Telemetry recordings to see how well the model generalizes
- [ ] Build an interactive app to explore predictions
