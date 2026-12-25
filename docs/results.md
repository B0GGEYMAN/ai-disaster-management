# Results

Everything below comes from simulated data. The numbers show that the pipeline works and how methods
compare on this simulator. They say nothing about skill on a real river, forest or fault.

Commands (Python 3.13, 2 CPU cores, defaults, seed 42):

```bash
python -m disaster_ai train
python -m disaster_ai evaluate
python -m disaster_ai run
```

A second column of results uses `train --seed 7`, to show how much a single seed can move a score.

## Flood: river stage at one gauge

Ten simulated years, hourly. Split in time order: 60% training, 20% validation, 20% test, with 14.5-day
gaps between them. The test period starts on 2023-01-15 and has 17,184 hours. It contains 10 crossings of
the 4.0 m danger level for seed 42 and 20 for seed 7.

"Rising" is the RMSE over hours in which the river rose by more than 0.3 m within the lead time. "Warned"
counts crossings with an alert in the preceding `2 x lead` hours. FAR is the share of alert episodes with
no crossing. The method picked on the validation period is in bold.

| Lead | Method | NSE | RMSE (m) | Rising (m) | Warned | FAR | Median warning |
|---|---|---|---|---|---|---|---|
| 3 h | persistence | 0.899 | 0.158 | 0.657 | 0/10 | n/a | n/a |
| | ridge | 0.981 | 0.069 | 0.226 | 9/10 | 0.00 | 2.0 h |
| | boosting, 8 leaves | 0.989 | 0.052 | 0.148 | 9/10 | 0.09 | 3.0 h |
| | **boosting, 31 leaves** | 0.991 | 0.046 | 0.129 | 9/10 | 0.17 | 3.0 h |
| | P90 as trigger | | | | 10/10 | 0.21 | 3.0 h |
| 6 h | persistence | 0.667 | 0.287 | 0.936 | 0/10 | n/a | n/a |
| | ridge | 0.941 | 0.121 | 0.406 | 9/10 | 0.23 | 5.0 h |
| | boosting, 8 leaves | 0.971 | 0.085 | 0.265 | 10/10 | 0.31 | 5.5 h |
| | **boosting, 31 leaves** | 0.975 | 0.078 | 0.249 | 10/10 | 0.21 | 6.0 h |
| | P90 as trigger | | | | 10/10 | 0.58 | 6.5 h |
| 12 h | persistence | 0.134 | 0.463 | 1.215 | 0/10 | n/a | n/a |
| | ridge | 0.667 | 0.287 | 0.918 | 10/10 | 0.54 | 7.5 h |
| | **boosting, 8 leaves** | 0.742 | 0.253 | 0.791 | 10/10 | 0.45 | 7.0 h |
| | boosting, 31 leaves | 0.736 | 0.256 | 0.798 | 10/10 | 0.47 | 7.0 h |
| | P90 as trigger | | | | 10/10 | 0.84 | 10.5 h |

What to take from it:

- Persistence reaches NSE 0.90 at 3 h while never warning of a flood. NSE alone is a poor guide here.
- Boosting beats ridge, but ridge is already most of the way there.
- At 12 h almost half of the alert episodes are false, and the nominal 80% range covers only 53% of rising
  hours (79% overall). Most of the flood-producing rain has not fallen yet when the forecast is made.
- With 10 events, one event moves "warned" by 10 points. For seed 7 the chosen 12 h model warned of 19 of
  20 with FAR 0.34 and NSE 0.815.

The Keras LSTM was **not** scored here, because TensorFlow was not installed on this machine. To add it
at 6 h, install the `lstm` extra and run `python -m disaster_ai evaluate --lstm`.

## Wildfire: will a zone have an ignition today?

Eight simulated years, 16 zones. The test period starts on 2023-06-09 and has 9,120 zone-days, of which
4.5% have an ignition. Brier skill is relative to the monthly climatology.

| Method | PR-AUC | ROC-AUC | Brier | Brier skill | PR-AUC, seed 7 |
|---|---|---|---|---|---|
| monthly climatology | 0.089 | 0.756 | 0.0414 | 0 | 0.072 |
| FWI only | 0.210 | 0.871 | 0.0382 | 0.077 | 0.134 |
| **logistic regression** | 0.267 | 0.880 | 0.0371 | 0.103 | 0.168 |
| gradient boosting | 0.228 | 0.873 | 0.0379 | 0.084 | 0.166 |

Logistic regression wins over boosting. That is partly by construction: the simulator draws ignitions from
a mostly log-linear rule. PR-AUC stays low because lightning and daily human activity are hidden from the
models, as they would be in practice. ROC-AUC looks good even for climatology, since it mostly rewards
knowing the season.

## Earthquake early warning (not prediction)

200 new events of magnitude 3.0 to 6.8, 8 stations, plus 200 one-minute records of noise with impulsive
disturbances.

| Measure | Seed 42 | Seed 7 |
|---|---|---|
| Events that triggered an alert | 84.5% | 79.5% |
| Largest missed magnitude | 3.66 | 3.80 |
| Mean absolute P-pick error | 0.067 s | 0.066 s |
| P arrivals not picked | 34.8% | 40.7% |
| Triggers that were not a P wave | 32.6% | 38.1% |
| Epicentre error, median / 90th percentile | 1.8 / 21.1 km | 1.4 / 17.8 km |
| Magnitude mean absolute error (bias) | 0.33 (+0.18) | 0.29 (+0.13) |
| Same, always guessing the training mean | 0.64 | 0.56 |
| Median time from origin to alert | 7.2 s | 7.1 s |
| Median S-wave lead at the towns, M 5 and above | 8.0 s | 7.9 s |
| Town and event pairs with no lead at all, M 5 and above | 4.0% | 3.3% |
| False alerts in 3.3 h of noise | 0 | 0 |

- Missed picks are mostly weak events at distant stations. Non-P triggers are S waves and local
  disturbances, and the association step removes them.
- The 90th percentile location error is large because many events lie at the edge of the array.
- Small events are overestimated, since only stations where the event was strong pick it up.
- Zero false alerts in 3.3 hours is weak evidence: by the rule of three, the true rate could still be
  about 0.9 per hour.
- The simulator and the locator share the same uniform crust, apart from a 2% random path error. Real
  crust would make location and pick association much harder.

## Satellite maps

Mean intersection over union on 20 synthetic tiles with mixed pixels, noise and 5% cloud.

| Target | Method | Seed 42 | Seed 7 |
|---|---|---|---|
| Flood water | NDWI > 0 | 0.28 | 0.31 |
| Flood water | NDWI, Otsu threshold | 0.84 | 0.85 |
| Burned area | dNBR >= 0.10 | 0.47 | 0.36 |
| Burned area | dNBR >= 0.27 | 0.64 | 0.61 |

The fixed threshold misses cells where water and vegetation mix. How large that gap is depends on the
mixing chosen in the simulator.

## The drill

`python -m disaster_ai run` places a design storm, a fire and an M 5.5 earthquake at the same moment. The
coincidence is deliberate, to exercise the decision layer.

- 15,434 messages in, 15,405 stored. All 29 injected faults were rejected (25 duplicates, and one each of
  malformed, out of range, future timestamp and unknown sensor).
- River at 2.68 m. The forecast was 4.29 m, 4.89 m and 5.48 m at 3, 6 and 12 h. The simulation went on to 4.09 m,
  5.65 m and 7.21 m: the 12 h forecast was 1.7 m too low, inside its 80% range of 3.47 to 7.36 m.
- The likely flood extent overlapped the later satellite map with IoU 0.49, the possible extent with 0.87.
- Earthquake estimated at M 5.8, 0.5 km from the true epicentre, 5.8 s after origin.
- Five CAP messages. Two of the four towns told to evacuate get a road route. Alder Ford gets none, because
  every road out crosses the possible flood extent. Eastfell gets none, because every road out crosses land
  with a fire probability of 10% or more within 12 h. Both are reported as needing another plan, and the
  flood warning tells Alder Ford so. An earlier version sent Eastfell through such a cell, because it
  checked roads only every 200 m.

The spread model has no reference to compare with, so no skill is claimed for it.
