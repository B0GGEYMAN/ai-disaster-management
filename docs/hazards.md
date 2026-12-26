# Hazard background

Short notes on the methods in the code, with the formulas as implemented.

## Flood

**Rainfall to runoff (simulator).** Soil is a bucket holding `S` of at most `Smax` = 120 mm. The share of
rain that runs off is `(S / Smax)^2`, so wet ground reacts more. Runoff passes through three linear
reservoirs in series (a Nash cascade):

```
dS/dt = I - Q,   Q = S / k     ->   Q[t] = Q[t-1] e^(-1/k) + I[t] (1 - e^(-1/k))
```

Discharge becomes stage by a power-law rating curve, `h = 0.4 + (Q / 11)^0.45`.

**Forecast.** The model predicts the change `h(t + lead) - h(t)` from lagged stage and rain totals. A
separate model gives the 10th and 90th percentile. Rain that falls after the forecast is issued is
unknown to it, which limits skill at 12 h.

**Extent.** A cell floods if its height above the nearest drainage (HAND; Nobre et al., 2011) is below
`stage - bankfull` and it is connected to the river. This is a static map, with no flow dynamics.

**Satellite.** `NDWI = (green - NIR) / (green + NIR)` (McFeeters, 1996) is high over water. The textbook
threshold is 0. Pixels that mix water and vegetation fall below it, so Otsu's method (1979) is offered
as well.

**Skill.** `NSE = 1 - sum((obs - sim)^2) / sum((obs - mean(obs))^2)` (Nash and Sutcliffe, 1970).

## Wildfire

**Fire Weather Index.** The Canadian system (Van Wagner, 1987) turns noon temperature, humidity, wind and
24 h rain into three moisture codes and three behaviour indices:

| Code | Meaning | Memory |
|---|---|---|
| FFMC | litter and fine fuels | hours to a day |
| DMC | loose organic layer | about two weeks |
| DC | deep organic layer | about two months |
| ISI | spread, from FFMC and wind | none |
| BUI | available fuel, from DMC and DC | none |
| FWI | fire intensity, from ISI and BUI | none |

The reference day (17 C, 42%, 25 km/h, no rain, April, starting at 85 / 6 / 15) gives FFMC 87.69,
DMC 8.55, DC 19.01, ISI 10.85, BUI 8.49 and FWI 10.10. The tests also check a five-day published sequence.
The day-length tables are for mid northern latitudes and need replacing for India. The danger bands in
the code are illustrative.

**Burned area.** `NBR = (NIR - SWIR) / (NIR + SWIR)` and `dNBR = NBR_before - NBR_after`. Class limits
of 0.10, 0.27, 0.44 and 0.66 are commonly used with Landsat (Key and Benson, 2006).

**Spread.** A probabilistic cellular automaton, similar in form to Alexandridis et al. (2008):

```
p = p0 (1 + f_fuel) exp(c V cos(a)) exp(0.078 slope_deg) / distance
```

`V` is wind speed in m/s and `a` the angle between wind and spread. `p0`, `c` and the time step were set
by hand. Repeating the run 40 times gives a burn probability map. Without any wind reading, the drill
takes the highest value of eight such maps, with 40 km/h wind in eight directions.

## Earthquake

**Earthquakes cannot be predicted.** No known method gives the time, place and size of a future
earthquake. Early *warning* is different: it detects an earthquake that has already started and sends a
message that travels faster than the damaging S wave. The gain is seconds, and places near the epicentre
get none.

1. **Pick.** STA/LTA compares mean energy in the last 0.4 s with the 8 s before it (after Allen, 1978)
   and triggers at a ratio of 6. The onset is then refined with an AIC change-point search.
2. **Locate.** Grid search over x, y and depth. At each node the origin time is the median of
   `t_pick - R / Vp`, so one stray pick cannot move the result. Four consistent stations are required.
3. **Magnitude.** `log10(Pv) = a + b M - c log10(R)`, where `Pv` is the peak P velocity in the first 1 to
   3 s and `R` the hypocentral distance. Published relations have this form (e.g. Wu and Zhao, 2006). The
   coefficients here are fitted to simulated events and cannot be used on real records.
4. **Lead time.** `t_S - t_alert = t_origin + R / Vs - t_alert`. A negative value is the blind zone.

The intensity estimate `I = 2 + 1.5 M - 3.2 log10(R)` is an illustrative formula, not a published
ground-motion model.

## References

- Alexandridis, A., Vakalis, D., Siettos, C. I., Bafas, G. V. (2008). A cellular automata model for forest
  fire spread prediction. *Applied Mathematics and Computation*.
- Allen, R. V. (1978). Automatic earthquake recognition and timing from single traces. *Bulletin of the
  Seismological Society of America*.
- Key, C. H., Benson, N. C. (2006). Landscape Assessment. In *FIREMON*, USDA Forest Service.
- McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in the delineation of
  open water features. *International Journal of Remote Sensing*.
- Nash, J. E., Sutcliffe, J. V. (1970). River flow forecasting through conceptual models, part I.
  *Journal of Hydrology*.
- Nobre, A. D., et al. (2011). Height Above the Nearest Drainage, a hydrologically relevant new terrain
  model. *Journal of Hydrology*.
- OASIS (2010). *Common Alerting Protocol Version 1.2*.
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems,
  Man, and Cybernetics*.
- Van Wagner, C. E. (1987). *Development and Structure of the Canadian Forest Fire Weather Index System*.
  Canadian Forestry Service.
- Van Wagner, C. E., Pickett, T. L. (1985). *Equations and FORTRAN Program for the Canadian Forest Fire
  Weather Index System*. Canadian Forestry Service.
- Wu, Y.-M., Zhao, L. (2006). Magnitude estimation using the first three seconds P-wave amplitude in
  earthquake early warning. *Geophysical Research Letters*.
