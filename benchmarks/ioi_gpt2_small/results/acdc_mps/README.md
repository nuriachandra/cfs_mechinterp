ACDC (original implementation) on IOI, run on a Mac (Apple GPU, `mps`). Stopped early, once the H100 runs in
`../acdc_h100/` were found to give identical results: logit difference thresholds 1.0 and 0.398 (same edges and
same number of evaluations as on the H100), and KL threshold 1.0. Kept as a cross-device check.
