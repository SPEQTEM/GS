# Phase Retrieval — Reconstruction Methods

This folder contains iterative phase-retrieval code extracted from the notebook
`Experimental data analysis-Clean.ipynb`. The four reconstruction methods and all
the helper functions they need are collected in [`reconstruction_methods.py`](reconstruction_methods.py).

## Dependencies

- `numpy`
- `numba` (all pixel loops are JIT-compiled with `nopython`, `parallel`, `fastmath`)
- `pyfftw` (all FFTs go through `pyfftw.builders`, using all CPU threads)

## The four reconstruction methods

All four recover a complex field (amplitude + phase) from measured intensity
(modulus) data. `Marchesini`, `Fienup_IO` and `Gerchberg_Saxton` work on a pair of
moduli — a near-field/support-side modulus `Module1` (or support mask) and a
far-field diffraction modulus `Module2`. `GPS_algorithm` works on a single
diffraction pattern plus a support mask.

### 1. `Marchesini(Module_IN, Support_IN, Phase=None, threshold=0.1, beta=0.9, N_iter=1000, Update_rate=100, GS=False)`

Saddle-point / hybrid input–output method with a real-space support constraint.
Each iteration projects the field onto the modulus constraint in Fourier space
(`Projector`: FFT → replace modulus, keep phase → inverse FFT), then splits the
change into a support part (`D_Field_S`) and an anti-support part (`D_Field_AS`)
and updates the field with `Field += Tau[0]*D_Field_S + Tau[1]*D_Field_AS`, where
`Tau = [1, beta]`. The modulus used for projection starts as the measured modulus
weighted by a broad Gaussian centered on the beam (`Module_G`); every `Update_rate`
iterations the Gaussian sigma is increased, progressively relaxing the weighting
toward the raw modulus. Error is recorded every `Update_rate` iterations, and the
run stops early when the error falls below a linearly decreasing threshold. With
`GS=True`, a final 500-iteration Gerchberg–Saxton polishing loop is appended.
Returns `(Field, ErrList)`.

### 2. `Fienup_IO(M1, M2, beta=0.9, Phase=None, N_iter=1000)`

Fienup's input–output algorithm. Each iteration: FFT the input field, impose the
far-field modulus `M2` keeping the phase, inverse FFT, then compute a correction
`Delta = M1*g'/|g'| − g' + M1*g'/|g'| − M1*g/|g|` from the output `g'` and input
`g`, and update `Input += beta*Delta`. Unlike plain error reduction, the feedback
parameter `beta` (default 0.9) damps the update and helps escape stagnation.
Returns `(Output, ERR)` with the modulus error per iteration.

### 3. `Gerchberg_Saxton(Module1, Module2, Phase=None, threshold=0.1, N_iter=1000)`

Classic Gerchberg–Saxton error-reduction loop: FFT the field, replace the
far-field modulus with `Module2` keeping the phase, inverse FFT, then directly
impose the near-field modulus `Module1` (keeping the phase) at every pixel. No
feedback parameter — the input is hard-projected each iteration, which is simple
but prone to stagnation. Stops early if the error drops below `threshold`.
Returns `(Field, ERR)`.

### 4. `GPS_algorithm(diffpat, supp, ntimes, isreal=False, sigma=0.01, initial=None)`

Gradient Pursuit (GPS) from the Miao group, a primal–dual method on a single
diffraction pattern `diffpat` with support `supp`. It maintains a Fourier-domain
iterate `z` and a dual variable `y`; each iteration applies a modulus step in
Fourier space (`z = (exp(i*phase)*diffpat + sigma*d)/(1+sigma)`), updates the dual
variable from `u_hat = ifft(2*z − z_old)`, and every `ntimes/10` iterations applies
a low-pass Gaussian filter whose cutoff `FX` grows from `2*n1/10` to `2*n1`
(OSS-style smoothing). The best iterate (lowest relative Fourier error) is kept
and restored periodically. With `isreal=True` the object is additionally
constrained to be real and positive inside the support. Returns `(u, u_best)`.

## Usage

```python
import numpy as np
from reconstruction_methods import Marchesini, Fienup_IO, Gerchberg_Saxton, GPS_algorithm

# Module2: measured diffraction modulus, Support: 0/1 support mask
Field, Err = Marchesini(Module2, Support, N_iter=100000, Update_rate=50)
phase = np.angle(Field)

# Output, ERR = Fienup_IO(Support.astype('float32'), Module2, beta=0.9, N_iter=100000)
# Field, ERR = Gerchberg_Saxton(Support.astype('float32'), Module2, N_iter=100000)
# u, u_best = GPS_algorithm(Module2, Support, ntimes=1000)
```

All inputs are normalised internally (unit norm), and `+1e-19` guards are added
where division by the modulus occurs.