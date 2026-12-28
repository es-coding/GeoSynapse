# Cell Lab | GPS-free cellular positioning
**ML-002A · Simulation benchmark · Python / NumPy / FastAPI**

Does predicting east/north offsets from a serving-cell proxy improve accuracy over predicting local coordinates directly? At 3 dB noise the relative ANN had a median error of 775.3 m versus 703.4 m for the matched direct model. It did not improve this setup. No field validation or subscriber data.

## Run on Windows (PowerShell, Python 3.12 recommended)
Extract first. Open the directory containing app.py.
```
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Visit http://127.0.0.1:8000 and http://127.0.0.1:8000/docs. Use Next case, then change noise without changing the position. The plot shows local meters. Near-coincident markers can overlap. Each TEST ID selects a synthetic observation, never a real subscriber. Ctrl+C stops the service.

Optional Docker: `docker build -t cell-lab .` then `docker run --rm -p 127.0.0.1:8000:8000 cell-lab`.
API: GET /demo/1?noise=3 for simulated cases 1–100. POST /predict accepts {"dbm":[-102,-98,-86,-90]} in A–D order for this fixed geometry. No truth required. Local educational service only.

## Reproduce the study
Stop the server and run `.\.venv\Scripts\python.exe engine.py` to regenerate metrics.csv and the three fold-0 models. Restart after training. Demo samples are the first 100 held-out observations of fold 0. Aggregate scores pool all five held-out folds.
 
|Estimator|Mean m|Median m|P90 m|
|---|---:|---:|---:|
|Strongest reference|1030.4|983.8|1670.3|
|Linear power centroid|900.9|794.5|1706.6|
|Absolute (4)|805.1|715.6|1461.6|
|Control (6)|799.5|703.4|1384.4|
|Relative (6)|846.5|775.3|1409.7|

Numbers in parentheses count features. The four powers alone feed Absolute. Control and Relative append the location of the strongest cell. Control learns (phone − square center)/2200. Relative learns (phone − serving proxy)/2200. Add back the respective origin after decoding. Both use identical initial weights. The reference can change abruptly at cell boundaries. This is a possible error source, not a tested explanation.
 
Read engine.py in order: simulate → inputs → train/fit → estimate → benchmark. Euclidean norms model propagation distances and score errors. Targets retain direction. Training stays at 3 dB. Evaluation changes only noise scale across 0,2,3,4,6,10 dB, keeping positions and random draws paired. At 10 dB the weighted centroid wins on median. No universal superiority claim.
## Design and limitations
- anchors_m.csv is sufficient to reproduce the experiment. Optional: install openpyxl separately and call engine.anchors() with CellDataSet.xlsx present to inspect the original selection. Sheet 510, LTE, MCC 510/MNC 10. Assumed standard OpenCellID column order. Decimal separators appear missing. Select only integer longitude 1068000..1068400 and latitude -62000..-61600, divide both by 10000. This is an inference, not a verified repair. Verify against the original CSV before geographic claims. Highest samples (minimum 5) per quadrant, ties by first row. Estimated cell coordinates are not surveyed towers. Local east/north meters relative to 106.80 E, 6.20 S via local equirectangular approximation. Rows ordered SW, SE, NW, NE.
- Seed 42. All four signals always observed. Power = -25 - 25 log10(max(distance_m,1)) + independent Gaussian noise with SD 3 dB. No antenna sectors, missing cells, handover, or clutter. Device positions are synthetic labels.
- Split 25 blocks (880 m square) into 5 groups by (column + 2*row) mod 5. Adjacent blocks may be in training. This tests spatial interpolation in one simulated layout, not transfer to new networks. Inputs standardized on each training fold. Target scaling uses the fixed study square. 4-16-2 or 6-16-2 tanh MLP, linear outputs, MSE, 500 full batch steps, learning rate 0.05, seed 7. One seed only.
- For a stronger study test multiple seeds and noise levels, then evaluate with consented real measurements and independent reference positions.

## Attribution
Cell reference data from [OpenCelliD](https://opencellid.org/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes: selected four records, inferred decimal scale and projected to local meters. Derived anchors_m.csv shared under the same license. Source workbook omitted. [Schema](https://docs.opencellid.org/docs/downloads/database-format).
