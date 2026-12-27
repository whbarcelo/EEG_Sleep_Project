# Results log
 
Setup (all runs): Sleep-EDF Cassette, subjects 0–29, night 1, Fpz-Cz only.
Subject split 20 train / 5 val / 5 test. Val = 5,455 windows.
Adam lr 1e-3, batch 64, 20 epochs, checkpoint = best val macro F1.
 
Seeds (same across all runs):
- Subject split: `rng = np.random.default_rng(seed=123)`
- Model weights: `torch.manual_seed(123)`
 
## Summary (validation)
 
| Run | Change | Best F1 (epoch) | Mean F1 (20 ep) | Kappa @ best | Accuracy | Min val loss |
|---|---|---|---|---|---|---|
| 1 | RawCNN, per-window z-score | 0.691 (6) | 0.670 | 0.681 | 0.76 | 0.711 |
| 2 | Per-subject normalization | 0.709 (12) | 0.683 | 0.715 | 0.79 | 0.664 |
| 3 | + Temporal context (prev/cur/next, shared encoder) | 0.750 (9) | 0.710 | 0.747 | 0.81 | 0.601 |
 
Mean F1 = average of the 20 per-epoch validation F1 values. Kappa @ best = kappa at the best-F1 epoch.
 
## Per-class F1 (best checkpoint)
 
| Run | W | N1 | N2 | N3 | REM |
|---|---|---|---|---|---|
| 1 | 0.85 | 0.29 | 0.80 | 0.81 | 0.71 |
| 2 | 0.86 | 0.27 | 0.82 | 0.84 | 0.75 |
| 3 | 0.87 | 0.38 | 0.84 | 0.85 | 0.81 |
 
## Per-class recall (best checkpoint)
 
| Run | W | N1 | N2 | N3 | REM |
|---|---|---|---|---|---|
| 1 | 0.81 | 0.26 | 0.87 | 0.80 | 0.67 |
| 2 | 0.81 | 0.21 | 0.89 | 0.81 | 0.76 |
| 3 | 0.81 | 0.37 | 0.87 | 0.84 | 0.85 |
 
## Confusion matrices
 
Rows = true stage, columns = predicted stage. Order: W, N1, N2, N3, REM.
 
Run 1:
```
[[1086   79   71    7   94]
 [  74   97  155    2   49]
 [  21   40 1715  110   88]
 [   1    0  144  576    0]
 [  32   83  234    1  696]]
```
 
Run 2:
```
[[1089   60   68    7  113]
 [  77   79  155    1   65]
 [  14   19 1759   75  107]
 [   1    0  133  587    0]
 [  17   49  183    0  797]]
```
 
Run 3:
```
[[1077   93   60    8   99]
 [  62  138  141    0   36]
 [   3   50 1721   82  118]
 [   1    0  116  604    0]
 [   3   62   97    0  884]]
```
 
## Notes
 
- **Run 2:** Hypothesis was better N3 (slow-wave amplitude preserved). N3 recall barely moved (0.80 → 0.81). The main gain was REM (recall 0.67 → 0.76; REM→N2 errors 234 → 183).
- **Run 3:** N1 recall 0.21 → 0.37, mostly from fewer N1→W and N1→REM errors; N1→N2 barely changed (155 → 141). N1 is predicted more often (column total 207 → 343), but precision still rose slightly (0.38 → 0.40). Context nearly eliminated N2→W (14 → 3) and REM→W (17 → 3). Validation curve is noisier (F1 0.65–0.75) and the train/val loss gap is widening.
