# LinkedIn draft
I built a GPS-free cellular localization simulation using NumPy and FastAPI. The experiment compares absolute coordinates with serving-cell-relative offsets across 5,000 synthetic positions and five spatial folds. With 3 dB noise, the six-input direct ANN achieved a median error of 703.4 m versus 775.3 m for relative regression. At 10 dB, a simple weighted centroid beat every ANN on median error. This is a controlled simulation using geometry adapted from OpenCelliD (https://opencellid.org, CC BY-SA 4.0). Field validation remains future work.

# Interview demo
1. Open case 1 at 3 dB. Relative wins on this case but loses on the aggregate median. Explain why one example cannot establish superiority.
2. Change to 10 dB. Contrast the weighted baseline with the matched neural models.
3. Show how train-only scaling and held-out spatial blocks work in engine.py.
4. Explain why accurate reference geometry, field measurements and independent test regions matter.
