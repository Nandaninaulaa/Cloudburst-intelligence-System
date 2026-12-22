# Data dictionary and score semantics

This document describes the fields used by the current dashboard and model
inference code, plus the training data fields that can be established from the
checked-in scripts. The feature schema in
[`src/prediction/feature_contract.py`](../src/prediction/feature_contract.py)
is authoritative for model input names, order, units and validation. Where
the extraction or training code does not establish a field's provenance,
accumulation interval or unit, that uncertainty is called out rather than
inferred.

## Weather source selection

The dashboard obtains current conditions and forecasts through
[`src/weather/service.py`](../src/weather/service.py).

- Without a usable `WEATHER_API_KEY`, Open-Meteo supplies current conditions,
  forecast and elevation.
- With a usable key, WeatherAPI supplies current conditions and forecast.
  When an Open-Meteo sample also succeeds, humidity, pressure and wind are
  blended as 20% WeatherAPI and 80% Open-Meteo. Temperature and precipitation
  remain WeatherAPI values. Open-Meteo also supplies the pressure and humidity
  readings used for three-hour deltas.
- If an optional Open-Meteo consensus or elevation lookup fails, the service
  continues with the available values; failed elevation is represented as
  `0`. A WeatherAPI current-observation failure is not retried through
  Open-Meteo.

Provider adapters convert wind speed to metres per second and visibility to
kilometres. Provider forecast timestamps are not converted to a common
timezone; the dashboard later reduces them to an `HH:MM` label.

## Current weather object (`wx`)

The service maps a provider observation into the dashboard's `wx` dictionary.
“Required for the model” means the field is needed by the tabular feature
builder; other fields may still be used for display or rule scoring.

| Dashboard field | Description | Unit / type | Source | Required? / missing behavior |
|---|---|---|---|---|
| `precip` | Current precipitation value | mm; number | Current provider observation | Required for inference. Provider supplies a current value; the app passes it to `precip_hour` without hourly aggregation. |
| `temp` | Air temperature | °C; number | Current provider observation | Required for inference. WeatherAPI treats it as required; Open-Meteo's adapter defaults an absent value to `0`. |
| `humidity` | Relative humidity | %; number | Current provider observation, or blended provider values | Required for inference and rule scoring. WeatherAPI treats it as required; Open-Meteo defaults an absent value to `0`. |
| `pressure` | Surface pressure | hPa; number | Current provider observation, or blended provider values | Required for inference and rule scoring. WeatherAPI treats it as required; Open-Meteo defaults an absent value to `0`. |
| `wind` | Wind speed | m/s; number | Current provider observation, or blended provider values | Required for inference and main-path rule scoring. Provider wind in km/h is converted to m/s. Open-Meteo defaults an absent value to `0`. |
| `pressure_delta` | Current pressure minus an earlier pressure reading | hPa/3h; number | Derived from current and approximately three-hour-old readings | Required by the model. Defaults to `0` if the earlier reading is unavailable. |
| `humidity_delta` | Current humidity minus an earlier humidity reading | %/3h; number | Derived from current and approximately three-hour-old readings | Required by the model. Defaults to `0` if the earlier reading is unavailable. |
| `lat` | Location latitude | degrees; number | Geocoding/provider result, or supplied coordinates | Required for model inference. |
| `lon` | Location longitude | degrees; number | Geocoding/provider result, or supplied coordinates | Required for model inference. |
| `wind_dir` | Wind direction label | provider text or `—`; string | Current provider observation | Optional; unavailable values become `—`. |
| `feelslike` | Apparent/feels-like temperature | °C; number | Current provider observation | Optional to the model. Open-Meteo uses air temperature because its adapter does not request apparent temperature; WeatherAPI falls back to air temperature if absent. |
| `vis` | Visibility | km; number or `—` | Current provider observation | Optional to the model. Unavailable values become `—`; Open-Meteo converts metres to km. |
| `uv` | UV index | provider numeric value or `—`; number/placeholder | Current provider observation | Optional to the model; unavailable values become `—`. |
| `cloud` | Cloud cover | %; number or `—` | Current provider observation | Optional to the model contract; used by the main-path rule score if available. Unavailable values become `—`. |
| `condition` | Human-readable weather condition | string | WeatherAPI text or Open-Meteo weather-code mapping | Display field, not a model feature. Open-Meteo uses `Unknown` for an unmapped code. |
| `elevation` | Elevation at the location | metres; number | Open-Meteo elevation lookup | Optional enrichment; service returns `0` if lookup fails. Used by the rule score. |
| `name` | Location name | string | Geocoder/provider | Display field, not a model feature. |
| `country` | Country label | string | Geocoder/provider | Display field, not a model feature; may be empty for coordinate-only queries. |
| `consensus` | Whether the WeatherAPI/Open-Meteo blend succeeded | boolean | Derived service status | Informational only; false if no blend was made. |

The provider adapters differ in how they handle incomplete responses.
WeatherAPI's core current fields are required and an incomplete response is
reported as a provider error. Open-Meteo defaults some absent core numeric
fields to zero before feature validation; zero may be valid for some fields,
so it is not always distinguishable from a reported zero.

### Precipitation interval caveat

The model contract calls `precip_hour` rainfall in the current hour and assigns
it `mm/h`. The live dashboard copies `wx["precip"]` directly into that field.
The WeatherAPI adapter reads `precip_mm`; the Open-Meteo adapter reads
`precipitation`; neither adapter aggregates that current observation into an
hourly total. The app code therefore establishes the provider field and its
millimetre unit, but does not establish that the live value has the same
accumulation interval as the model's `mm/h` training feature.

## Tabular model inputs (`TABULAR_V1`)

These are the 16 inputs, in the exact order required by Random Forest,
XGBoost and Stacking models. Every column is required at inference. Numeric
inputs must be finite and satisfy the contract ranges; invalid or missing
values raise `FeatureContractError`. All dates are integers.

| Field | Plain-language description | Unit / expected type | Source | Missing or unavailable handling |
|---|---|---|---|---|
| `Latitude` | Prediction location's latitude | degrees; number, -90 to 90 | `wx["lat"]` or explicit watchlist coordinates | Required; rejected if missing or invalid. |
| `Longitude` | Prediction location's longitude | degrees; number, -180 to 180 | `wx["lon"]` or explicit watchlist coordinates | Required; rejected if missing or invalid. |
| `precip_hour` | Rainfall value treated as current-hour precipitation | mm/h in the model contract; number >= 0 | Main/watchlist: current provider `precip`; historical training: local prepared dataset | Required; rejected if missing or invalid. Live accumulation-interval equivalence is not established (see caveat above). |
| `year` | Calendar year of the prediction | whole number, 1900–2200 | Prediction timestamp | Required; generated by the application clock. |
| `month` | Month of the prediction | whole number, 1–12 | Prediction timestamp | Required; generated by the application clock. |
| `day` | Day of month | whole number, 1–31 | Prediction timestamp | Required; generated by the application clock. |
| `hour` | Hour of day | whole number, 0–23 | Prediction timestamp | Required; generated by the application clock. |
| `rain_lag1` | Rainfall value one history step earlier | mm/h; number >= 0 | Main path: session rainfall history. Watchlist: no stored history. Training: prepared local dataset | Required; main path fills a short history with `0`; watchlist always uses `0`. |
| `rain_lag2` | Rainfall value two history steps earlier | mm/h; number >= 0 | Same as `rain_lag1` | Required; same zero-fill behavior. |
| `rain_lag3` | Rainfall value three history steps earlier | mm/h; number >= 0 | Same as `rain_lag1` | Required; same zero-fill behavior. |
| `humidity` | Relative humidity | %; number, 0–100 | Main/watchlist: provider observation. Training: synthetic value generated in `train_rf.py` | Required; rejected if missing or invalid after provider handling. |
| `pressure` | Surface pressure | hPa; number, 300–1100 | Main/watchlist: provider observation. Training: synthetic value generated in `train_rf.py` | Required; rejected if missing or invalid after provider handling. |
| `wind` | Wind speed | m/s; number >= 0 | Main/watchlist: provider observation. Training: synthetic value generated in `train_rf.py` | Required; rejected if missing or invalid after provider handling. |
| `temp` | Air temperature | °C; number, -90 to 60 | Main/watchlist: provider observation. Training: synthetic value generated in `train_rf.py` | Required; rejected if missing or invalid after provider handling. |
| `pressure_delta` | Current pressure minus pressure approximately three hours earlier | hPa/3h; finite number | Main/watchlist: derived provider trend. Training: synthetic value generated in `train_rf.py` | Required; runtime trend defaults to `0` when the older reading is unavailable. |
| `humidity_delta` | Current humidity minus humidity approximately three hours earlier | %/3h; number, -100 to 100 | Main/watchlist: derived provider trend. Training: synthetic value generated in `train_rf.py` | Required; runtime trend defaults to `0` when the older reading is unavailable. |

`year`, `month`, `day` and `hour` are produced from Python's naive
`datetime.now()` in the application process. No timezone is attached or
converted. Therefore their effective timezone is the host's local timezone.

The main live path stores rainfall values in Streamlit session state, seeds
short history with zeros, and appends the current provider value on reruns.
The values are treated as successive hourly readings, but the history entries
do not carry timestamps; the code does not verify that reruns are exactly one
hour apart.

## Forecast fields

The weather service returns forecast rows as `time`, `precip`, and `humidity`.
These are distinct from current-observation fields.

| Field | Description | Unit / expected type | Source | Required / missing handling | Time convention |
|---|---|---|---|---|---|
| `time` | Short forecast time label shown by the dashboard | string (`HH:MM`) | Derived from the last five characters of the provider's `HourlyForecast.local_time` | Forecast rows have a label; if forecast retrieval fails, service returns an empty list | The underlying provider timestamp is passed through without timezone normalization, then reduced to `HH:MM`; its date and timezone are not retained in the dashboard row. |
| `precip` | Forecast precipitation for an hour | mm; provider numeric value, potentially unavailable | Provider hourly forecast | Forecast is optional overall. An absent key defaults to `0` in the lead-time scan; a present null value is not converted and can fail feature validation. | Corresponds to the provider's forecast timestamp; provider timezone semantics are not normalized by the app. |
| `humidity` | Forecast relative humidity | %; provider numeric value, potentially unavailable | Provider hourly forecast | Forecast is optional overall. An absent key falls back to current humidity in the lead-time scan; a present null value can fail feature validation. | Same provider timestamp convention. |

For the optional main-path lead-time scan, the application examines at most 12
forecast rows and only runs the scan when live mode, forecast data and a
Stacking model are all available. The scan uses forecast precipitation and
humidity, but carries current temperature and wind forward, estimates future
pressure as current pressure minus 2 hPa, and supplies fixed deltas of -2 hPa
and +5 percentage points. Those pressure and trend values are derived
assumptions, not provider forecast observations. The scan uses the app's
`now + timedelta(...)` timestamps, not the forecast row's timestamp value.

## Rainfall sequence model input (`RAINFALL_SEQUENCE_V1`)

The optional LSTM receives four rainfall values, oldest first:

1. `rain_lag3`
2. `rain_lag2`
3. `rain_lag1`
4. `precip_hour`

Each is expected in mm/h and must be finite and non-negative. Short history is
zero-filled as described above. The saved MinMax scaler scales four values;
the model input shape is `(samples, 4, 1)`. It has no separate temperature,
humidity, pressure, location or timestamp input.

## Training and preprocessing provenance

`train_rf.py` loads an external/local `ml_ready_lagged.csv` and selects the
tabular columns by `TABULAR_V1`. The checked-in training script explicitly
creates `humidity`, `pressure`, `wind`, `temp`, `pressure_delta` and
`humidity_delta` from seeded random distributions conditioned on rainfall.
They are synthetic training features, not observations from WeatherAPI,
Open-Meteo or GPM. At runtime, those same feature names are populated from
weather-provider observations and derived trends.

The label-generation scripts define `label` as `1` when `precip_hour >= 100`
and `0` otherwise. This is a threshold-derived target, not a verified
historical declaration of cloudburst events.

For the training file, the source code establishes only that the listed columns
are read from an external prepared CSV. It does not establish the original
provenance or units of that CSV's coordinates, timestamps, rainfall, lag
columns or labels beyond the assumptions encoded by the feature contract and
label scripts. In addition, `prepare_ml_data.py` sorts rows by time and applies
`shift()` to the whole dataframe rather than grouping by latitude/longitude;
the script therefore does not guarantee that each training lag comes from the
same location.

The repository contains multiple extraction variants with differing output
schemas. For example, some read `Grid/precipitation`, another reads
`Grid/precipitationCal`; some retain grid coordinates while another averages
the selected region into one value. The checked-in extraction code does not
consistently document the source-product units or the exact accumulation
interval. Some filenames and comments imply half-hourly or hourly rainfall,
but that alone does not establish the units. The raw HDF5 and prepared CSV
files are not included, so the exact provenance and units of the local
training rows cannot be independently confirmed from this repository.

## Main prediction versus watchlist

| Behavior | Main prediction | Watchlist inference |
|---|---|---|
| Location | Selected city or coordinate query resolved by the weather service | Saved coordinates are passed directly as a `latitude,longitude` query and explicitly used in the feature row |
| Current weather | Current provider observation | Current provider observation |
| Rainfall history | Uses session history; short history is zero-filled | No stored rainfall history; all three lags are set to `0` |
| Forecast | Retrieved for live mode; can power charts and the conditional lead-time scan | Not fetched or used by `predict_for_watchlist()` |
| Model combination | Same availability-dependent ML combination described below | Same availability-dependent ML combination |
| Rule score inputs | Rainfall, humidity, pressure, cloud when available, wind, elevation | Rainfall, humidity, pressure and elevation; watchlist rule does not add the main path's cloud and wind points |
| Rainfall/humidity floor | Raises final index to at least 90 if rainfall >150 and humidity >90 | Same floor condition |

The rainfall history is based on app session values, not a timestamped
independent hourly observation store. Watchlist lags being zero means its
feature row is not equivalent to a row with measured prior-hour rainfall.

## Score terminology

### Individual model outputs

For Random Forest, XGBoost and Stacking, the app takes class-1 output from
`predict_proba()` and multiplies it by 100. If the optional LSTM is loaded, its
sigmoid output is also multiplied by 100. These are individual model outputs
on a 0–100 scale; the repository does not establish that they are calibrated
probabilities.

### Combined ML score

The app combines available models as follows:

| Available models | Combined ML score |
|---|---|
| LSTM and Stacking | 50% LSTM + 50% Stacking |
| LSTM and XGBoost, without Stacking | 40% LSTM + 30% XGBoost + 30% Random Forest |
| LSTM and Random Forest only | 60% LSTM + 40% Random Forest |
| Stacking, without LSTM | Stacking output |
| XGBoost and Random Forest, without LSTM or Stacking | 50% XGBoost + 50% Random Forest |
| Random Forest only | Random Forest output |

The configured models can be disabled or unavailable; the active combination
depends on which compatible artifacts load.

### Hybrid model risk index

The main path calculates a rule score from rainfall, humidity, pressure, cloud
cover when available, wind and elevation, capped at 100. It then calculates:

```text
hybrid index = 0.6 × combined ML score + 0.4 × rule score
```

There is an additional floor: if rainfall is greater than 150 and humidity is
greater than 90%, the index is at least 90. The watchlist uses the same
60/40 blend and floor, but its rule score omits cloud-cover and wind points.

This 0–100 hybrid model risk index is a heuristic score, **not a calibrated
probability**.

### Display band

The band is a UI grouping of the final hybrid index, not another model output:

| Hybrid index | Display band |
|---|---|
| 0–40 inclusive | LOW |
| Greater than 40 through 65 inclusive | MODERATE |
| Greater than 65 through 85 inclusive | HIGH |
| Greater than 85 through 100 | SEVERE |

These bands are not official warning thresholds.

### Model-agreement heuristic

The agreement indicator uses the spread of available individual model outputs.
With more than one available output, the code calculates:

```text
max(10, 100 − standard_deviation_of_model_outputs × 2.5)
```

With one available model, it assigns `85`. The label is High above 80,
Moderate above 50, and Low otherwise. It is a heuristic indicator of model
output agreement; it is **not a statistical confidence interval** and does not
measure calibration or real-world certainty.

## Related documentation

- [Feature contract](feature-contract.md): model input schema and validation.
- [Model validation limitations](model-validation.md): evaluation caveats.
- [Weather providers](weather-providers.md): provider selection and behavior.
