# Architecture

Each layer is a subpackage of `disaster_ai` and only passes plain data to the next one: messages,
rows, arrays, then files. `scenario.py` wires them together for one drill.

```mermaid
flowchart TB
    subgraph L1["1. Sensing"]
        G["River and rain gauges"]
        W["Weather stations"]
        S["Seismometers, picking on site"]
        T["Satellite tiles"]
    end
    subgraph L2["2. Ingestion"]
        B["Message bus: in-process or MQTT"] --> V["Validate and de-duplicate"]
    end
    subgraph L3["3. Storage"]
        DB[("SQLite time series and alerts")]
        GJ[("GeoJSON layers")]
    end
    subgraph L4["4. Processing"]
        F["Causal gap filling and features"]
        I["NDVI, NDWI, NBR"]
    end
    subgraph L5["5. Intelligence"]
        FL["River stage and inundation"]
        FI["FWI, ignition risk, spread"]
        EQ["Quake location and magnitude"]
    end
    subgraph L6["6. Decision"]
        R["Risk fusion and alert level"] --> C["CAP 1.2 messages"]
        R --> E["Evacuation routes"]
        R --> A["Unit allocation"]
    end
    subgraph L7["7. Presentation"]
        API["Read-only REST API"] --> D["Dashboard"]
    end
    G --> B
    W --> B
    S --> B
    V --> DB
    DB --> F
    T --> I
    F --> FL
    F --> FI
    DB --> EQ
    FL --> R
    FI --> R
    EQ --> R
    I -. "checks the forecast afterwards" .-> GJ
    C --> DB
    E --> GJ
    DB --> API
    GJ --> API
```

## What each layer does

| Layer | Package | Input | Output |
|---|---|---|---|
| 1 Sensing | `sensing` | random seed | gauge and weather readings, waveforms, 4-band tiles |
| 2 Ingestion | `ingestion` | JSON messages or CSV files | validated `Reading` objects, reject counts |
| 3 Storage | `storage` | readings, alerts, geometry | SQLite tables, GeoJSON files |
| 4 Processing | `processing` | stored series, tiles | model features, index rasters, water and burn masks |
| 5 Intelligence | `intelligence` | features, picks | stage forecasts with ranges, ignition probability, burn probability, quake estimate |
| 6 Decision | `decision` | probabilities per town | alert levels, CAP XML, routes, unit allocation |
| 7 Presentation | `presentation` | files of one run | REST API and dashboard on 127.0.0.1 |

## Design choices

- **Seismometers send picks, not waveforms.** Each station runs STA/LTA itself and publishes onset
  time and peak amplitudes. This keeps the messages small, which is what early warning needs.
- **Satellite tiles skip the bus.** They are large and arrive hours apart, so they go straight to
  processing. In the drill, a simulated pass 12 hours later is used only to check the forecast.
- **Causal and offline gap filling are separate functions.** Interpolation looks at values after the
  gap, so it is never used in front of a forecast.
- **The decision layer works with probabilities.** It does not know which model produced them, so a
  model can be replaced without touching alerts or routing.
- **Roads are judged against the pessimistic extent** (90th percentile flood, 10% fire
  probability). A town may still use roads within 1.2 km of itself, because it leaves before the
  hazard arrives. These legs are marked "before impact only". Fire and water that are already there
  close a road everywhere. A bridge deck spans the river only; the road that leads to it must be dry.
- **No data is not "Normal".** A risk that cannot be judged is `null` in the state, "no data" on the
  dashboard and Advisory for every town. The state, the terminal and the dashboard name the sensors
  without usable data.
  - *Flood* is unknown if the river gauge is silent for more than 6 h, shows the same value 12 times or
    reads too low, or if all rain gauges are silent for more than 2 h. No bridge counts as open then. Up
    to those 2 h, the last reported rain is assumed to go on.
  - "Too low" is a sign of drift or of a gauge that slipped. A river level is not trusted if it is more
    than 0.3 m below the record, which is the lowest trusted level older than a week. Levels that are not
    trusted are not used and never join the record, or a gauge that stays low would soon set its own
    standard. The first ten days of a record have nothing to be compared with.
  - A flood lifts a low gauge above its record again, just when it matters: a gauge that is 2 m too low
    looked fine in 312 of 345 simulated cases with the river above 3 m. So the gauge stays unusable for a
    week after three bad levels. That leaves 1 of those 345 cases. A repaired gauge comes back by itself
    after that week. A single wild value has no effect, except that the gauge is unusable while it is the
    newest.
  - On eight simulated rivers of two years each this never hit a healthy gauge (138,972 hours). A real
    record low would cost some days of needless Advisory.
  - One gauge cannot show everything. If it is only 1 m too low, 30 of 335 such cases stay unnoticed. A
    drift of 1 cm an hour for three days is found in the default drill, but half of that is not found with
    drill seed 7: the flood risk of Alder Ford falls from 56% to 43%. An upward drift is never found and
    gives false warnings. Only a second river gauge to compare with would show these.
  - *One or two silent rain gauges* must not look like dry weather. A missing hour always takes the mean of
    the gauges that did report for it. Every town note says "Rain estimated from 1 of 3 gauges", and no
    town is below Advisory for floods, if a gauge is silent now, missed 6 or more of the last 72 h (as far
    back as the rain totals go), or if no gauge reported for one of these hours. With two gauges silent,
    the flood risk of Alder Ford in the default drill used to fall from 76% to as little as 7%. Now it
    stays between 71% and 77%. With drill seed 7 and the same models it is 56% with all gauges, and still
    falls to 40% in the worst case. A storm that passes only over silent gauges remains invisible.
  - Fewer missing hours are filled without a note, because single messages are always lost. With 1% of
    them lost, a note for every gap put Alder Ford at a needless Advisory in 86 to 88% of all hours. Now it
    is 0% in three simulations of two years, and 16 to 17% with the gauge outages of the simulator, which
    last up to 8 h. The price: 9 of 1,288 hours that deserve at least an Advisory show Normal.
  - *A blocked rain gauge* keeps reporting 0, which looks exactly like dry weather. Nothing here notices
    it: with two gauges blocked for 24 h, the flood risk of Alder Ford falls from 76% to 6%. Gauges need
    cleaning, and somebody who compares them with their neighbours after rain.
  - A river that is really steady can look like a frozen gauge. The simulated gauge has 3 cm of noise, so
    it never does. A real gauge that rounds to 1 cm may repeat a value for 12 h in dry weather: on the
    simulated river, in 5% of all hours with 3 mm of noise and in 42% without any. The result is an
    Advisory too many. `FROZEN_READINGS` in `scenario.py` has to be raised for such a gauge.
  - *Wildfire*: if some weather stations report, a silent one takes their mean for that day. If every
    station has been silent for more than 24 h, the risk of a new fire is unknown. The spread of a fire
    that burns already is then modelled with a cautious assumption: 40 km/h wind, once in each of eight
    directions, and the highest value counts for each cell. The map, the levels, the routes and the fire
    engines all use it, and the town notes say so. In the default drill Eastfell, 3 km from the fire,
    stays at Watch with 14 fire engines. It used to drop to Advisory with none.
  - Those 40 km/h are a judgement, not a calculated value. The highest noon wind in the simulated record of
    the default drill is 43 km/h. The wind direction is a constant of the drill even when the stations
    work, because none of them measures it. One of the eight directions is that constant, so for 64 fires
    2 or 4 km from a town no town got a lower level than with real wind of 10, 32 or 40 km/h. This is not
    guaranteed for other wind: with 43 km/h, 3 of 512 town levels were one step lower, and with 40 km/h
    from half way between two of the eight directions, 7 of 1,024. The price of the assumption is that it
    also warns of towns that the real wind would spare.
  - Eight winds that cannot blow together also close roads together. In 12 of 67 cases a town that had a
    road with real wind lost it. So a town without a road is planned again with only the present fire
    closing roads. Its route then says that the fire may reach this road, because the wind is unknown, in
    the terminal, on the dashboard and in the text of a Warning.
  - *Earthquake* cannot be treated this way. Seismometers only send picks, so eight dead ones look like a
    quiet day. The town notes, the terminal and the dashboard say so.
  - What is there now still counts: a town that is under water at the measured river level, or that has a
    fire in it, stays at Warning.
- **Every CAP message has status `Exercise`.** There is no code path that sends one as `Actual`.

## REST API

All endpoints are read-only `GET`. Errors are JSON with a 4xx code.

| Path | Returns |
|---|---|
| `/api/health` | status and number of readings |
| `/api/state` | full result of the drill |
| `/api/region` | towns, shelters, stations, coarse elevation |
| `/api/layers/<name>` | GeoJSON; names are listed in the 404 message |
| `/api/readings?sensor=&variable=&limit=` | latest values, at most 5000 |
| `/api/alerts`, `/api/alerts/<id>.xml` | alert list, one CAP message |
| `/api/fwi?temp=&rh=&wind=&rain=&month=` | one day of the FWI system; optional `ffmc`, `dmc`, `dc` |

## Using recorded data

`ingestion/csv_loader.py` checks each file against a schema and rejects missing columns, bad types and
implausible values. Times are read as UTC unless they carry an offset. Extra columns and
blank rows are ignored. Empty weather cells take the mean of the other zones for that day.

Some files that look usable are refused, with the reason, because they would be misread:

- river records whose rows are not whole hours apart, such as half-hourly data: sum the rain and average
  the stage per hour first;
- rain above 200 mm in one hour, the same limit as for live readings (9999 often means "missing");
- rows with more fields than the header, as R's `write.table` writes with row names: use
  `row.names = FALSE`;
- rows without a time.

Flood and fire records must be long enough for the time split:
about 73 and 75 days at least, and far more to be of any use.

| File | Columns | Used by |
|---|---|---|
| `hydro.csv` | `time`, `stage_m`, one or more `rain_<name>_mm`; hourly | `train --data DIR` |
| `fire_weather.csv` | `date`, `zone`, `temp_c`, `rh_pct`, `wind_kmh`, `rain_mm`, `wildland` (0 to 1), `dist_town_km`, `ignition` (0 or 1); daily at noon | `train --data DIR` |
| FIRMS-style hotspots | `latitude`, `longitude`, `acq_date`, `acq_time`, `frp` | `run --hotspots FILE` |
| USGS-style catalogue | `time`, `latitude`, `longitude`, `depth`, `mag` | `run --quakes FILE` (map only) |

`python -m disaster_ai simulate` writes the first two files, so their format can be copied. Indian
river-gauge records (for example from CWC) have no single public CSV layout that this project could
target; rename the columns to the `hydro.csv` layout first.

For a real basin, `region.py` (terrain, river, roads, towns, stations) and `BANKFULL_M` in `config.py`
must be replaced too. The drill itself always uses the simulated basin, and its forecast expects models
trained on the same rain gauges.

## Live sensors over MQTT

No command starts this. The adapter needs `pip install -e ".[mqtt]"` and a broker, and has been tested with
a stand-in client only, not with the real `paho-mqtt` package or a real broker. A service would start like
this:

```python
bus = MqttBus("broker.example", username="collector", password=os.environ["MQTT_PASSWORD"],
              ca_file="ca.pem")
validator = Validator(demo_region().stations, time.time, max_age_s=45 * 86400)
service = IngestService(bus, Store("live.sqlite"), validator, batch=1)  # store each reading at once
```

- **Encryption.** `ca_file` turns on TLS (port 8883). Without it only a broker on the same computer is
  accepted.
- **One broker account for each sensor.** A sensor sends to `sensors/<id>/<variable>`, and a reading that
  names another sensor or variable than its topic is refused as `wrong_topic`. This helps only if the
  broker limits each account to `sensors/<id>/#`. With one shared account, whoever has it can report for
  every sensor, and the first reading for a time wins. The account of the collector should only read
  `sensors/#`. In the access file of Mosquitto, with the sensor id as user name (not tried here):

  ```
  pattern write sensors/%u/#

  user collector
  topic read sensors/#
  ```
- **Time.** Readings more than 5 minutes ahead of the clock or older than the record (`max_age_s`) are
  refused. A time far in the past used to stop the processing.
- **A database that cannot be written**, for example because it is locked, does not stop the service. It logs
  the error, keeps up to 100,000 readings and tries again with the next batch.
- **What remains.** Whoever steals the account of a sensor can still send plausible false values for it. They
  can also fill the disk with invented times inside the record, because there is no limit on the number of
  readings. Compare neighbouring sensors, limit the message rate at the broker and withdraw a stolen
  account there.
