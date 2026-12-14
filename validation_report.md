# Validation report

Overall: **ALL CHECKS PASSED** (25/25)

Rows: 100,000 | pumps: 20 | readings/pump: 5000 | interval: 60 s | seed: 42

Synthetic data for pipeline testing only; fault-to-sensor relationships are configurable assumptions, not validated Q45 physics.

## Checks

| | check | detail |
|---|---|---|
| PASS | columns match schema (all files) |  |
| PASS | model feature columns are exactly the 10 expected, in order | temperature_c, x_rms_velocity, y_rms_velocity, z_rms_velocity, x_hf_acceleration, y_hf_acceleration, z_hf_acceleration, x_crest_factor, y_crest_factor, z_crest_factor |
| PASS | features finite numeric (no NaN/inf) |  |
| PASS | per-pump chronological, constant interval, contiguous rows | interval=60s, 20 pumps |
| PASS | readings per pump == config | 5000 per pump |
| PASS | no pump appears in more than one split | train=12; calibration=3; test=5 |
| PASS | split files together equal the combined file |  |
| PASS | train split is healthy-only (no fault, no sensor glitch) | 60,000 rows |
| PASS | calibration split is healthy-only (no fault, no sensor glitch) | 15,000 rows |
| PASS | no label/id column is a model feature |  |
| PASS | label columns internally consistent |  |
| PASS | glitches only in configured splits |  |
| PASS | test split has healthy and fault readings | healthy=18,670, fault=6,330 |
| PASS | every configured fault type has the requested number of episodes | {'bearing_wear': 3, 'cavitation': 3, 'imbalance': 3, 'looseness': 3, 'misalignment': 3, 'overheating': 3} |
| PASS | each fault type spans subtle and severe severities | {'bearing_wear': {'min': 0.11, 'max': 0.71}, 'cavitation': {'min': 0.2, 'max': 0.7}, 'imbalance': {'min': 0.23, 'max': 0.9}, 'looseness': {'min': 0.24, 'max': 0.96}, 'misalignment': {'min': 0.15, 'max': 0.88}, 'overheating': {'min': 0.22, 'max': 0.83}} |
| PASS | all fault events are in test split only |  |
| PASS | healthy readings exist before and after every fault episode |  |
| PASS | fault episodes separated by the configured minimum gap | smallest gap = 257 readings |
| PASS | test split contains a healthy control pump with no faults |  |
| PASS | physical-range sanity on non-glitch rows (vel/hf>=0, crest>=1, 5<=T<=130 C) |  |
| PASS | all operating modes present; every pump has a stop/startup cycle | {'running_normal': 39871, 'running_high': 32097, 'running_low': 22365, 'stopped': 4766, 'startup': 636, 'shutdown': 265} |
| PASS | benign transients present in every split | {'calibration': 21, 'test': 34, 'train': 81} |
| PASS | replay windows are (window,10), built per pump only |  |
| PASS | no fault type shifts all 10 channels by |z|>2 (faults not trivially visible everywhere) | channels with |median z|>2 per type: {'bearing_wear': 5, 'cavitation': 3, 'imbalance': 2, 'looseness': 8, 'misalignment': 6, 'overheating': 1} |
| PASS | re-running the generator with the saved config reproduces the CSV byte-for-byte | 1b24537656cad4ad... |

## Splits (pump-level, no overlap)

| split | pumps | rows | fault_rows | glitch_rows | transient_rows | fault_row_% |
|---|---|---|---|---|---|---|
| calibration | 3 | 15000 | 0 | 0 | 198 | 0.000 |
| test | 5 | 25000 | 6330 | 418 | 320 | 25.300 |
| train | 12 | 60000 | 0 | 0 | 824 | 0.000 |

## Events by type and split

| event_type | calibration | test | train |
|---|---|---|---|
| benign_transient | 21 | 34 | 81 |
| fault | 0 | 18 | 0 |
| operating_stop | 4 | 19 | 30 |
| sensor_glitch | 0 | 100 | 0 |

## Fault episodes per type

| subtype | episodes | min_peak | max_peak | mean_labeled_rows |
|---|---|---|---|---|
| bearing_wear | 3 | 0.112 | 0.706 | 415.000 |
| cavitation | 3 | 0.202 | 0.698 | 331.667 |
| imbalance | 3 | 0.228 | 0.903 | 321.667 |
| looseness | 3 | 0.243 | 0.959 | 347.667 |
| misalignment | 3 | 0.147 | 0.884 | 332.667 |
| overheating | 3 | 0.218 | 0.831 | 361.333 |

## Every fault episode (top_channel = channel with largest median |z| in persist phase)

| event_id | pump_id | subtype | peak_severity | labeled_rows | recovery | top_channel | top_|z| |
|---|---|---|---|---|---|---|---|
| P11_F04_bearing_wear | PUMP_11 | bearing_wear | 0.112 | 395 | maintenance | x_hf_acceleration | 3.400 |
| P06_F02_bearing_wear | PUMP_06 | bearing_wear | 0.486 | 336 | maintenance | x_hf_acceleration | 9.500 |
| P12_F01_bearing_wear | PUMP_12 | bearing_wear | 0.706 | 514 | gradual | x_hf_acceleration | 10.100 |
| P12_F02_cavitation | PUMP_12 | cavitation | 0.202 | 312 | maintenance | x_hf_acceleration | 3.300 |
| P06_F03_cavitation | PUMP_06 | cavitation | 0.353 | 411 | maintenance | x_hf_acceleration | 4.000 |
| P06_F04_cavitation | PUMP_06 | cavitation | 0.698 | 272 | gradual | x_hf_acceleration | 12.400 |
| P11_F02_imbalance | PUMP_11 | imbalance | 0.228 | 308 | maintenance | x_rms_velocity | 3.800 |
| P11_F01_imbalance | PUMP_11 | imbalance | 0.445 | 285 | maintenance | x_rms_velocity | 6.600 |
| P06_F05_imbalance | PUMP_06 | imbalance | 0.903 | 372 | gradual | x_rms_velocity | 11.600 |
| P12_F04_looseness | PUMP_12 | looseness | 0.243 | 442 | gradual | y_rms_velocity | 2.300 |
| P08_F02_looseness | PUMP_08 | looseness | 0.443 | 284 | maintenance | y_rms_velocity | 4.600 |
| P08_F04_looseness | PUMP_08 | looseness | 0.959 | 317 | maintenance | y_rms_velocity | 6.200 |
| P08_F03_misalignment | PUMP_08 | misalignment | 0.147 | 245 | maintenance | z_rms_velocity | 3.300 |
| P08_F01_misalignment | PUMP_08 | misalignment | 0.453 | 370 | gradual | z_rms_velocity | 9.400 |
| P11_F03_misalignment | PUMP_11 | misalignment | 0.884 | 383 | gradual | z_rms_velocity | 12.200 |
| P08_F05_overheating | PUMP_08 | overheating | 0.218 | 420 | maintenance | temperature_c | 1.400 |
| P12_F03_overheating | PUMP_12 | overheating | 0.319 | 397 | maintenance | temperature_c | 3.400 |
| P06_F01_overheating | PUMP_06 | overheating | 0.831 | 267 | maintenance | temperature_c | 6.600 |

## Median z-score by fault type and channel (persist phase)

| simulated_fault_type | temperature_c | x_rms_velocity | y_rms_velocity | z_rms_velocity | x_hf_acceleration | y_hf_acceleration | z_hf_acceleration | x_crest_factor | y_crest_factor | z_crest_factor |
|---|---|---|---|---|---|---|---|---|---|---|
| bearing_wear | 0.900 | 1.800 | 1.700 | 1.000 | 8.800 | 7.900 | 3.100 | 5.300 | 4.100 | 1.400 |
| cavitation | 0.200 | 0.800 | 0.900 | 1.000 | 4.300 | 4.300 | 3.200 | 1.800 | 1.400 | 1.500 |
| imbalance | 0.600 | 5.800 | 4.900 | 0.500 | 0.300 | 0.200 | 0.000 | -0.600 | -1.100 | 0.000 |
| looseness | 0.700 | 4.000 | 4.100 | 3.500 | 3.200 | 2.900 | 2.000 | 2.400 | 2.500 | 2.100 |
| misalignment | 2.000 | 3.400 | 3.100 | 9.400 | 2.100 | 2.200 | 2.800 | 0.900 | 0.600 | 1.200 |
| overheating | 2.300 | 0.700 | 0.600 | 0.700 | 1.100 | 1.100 | 0.400 | -0.000 | 0.100 | -0.000 |

## Operating-mode share of rows

| operating_mode | percent_rows |
|---|---|
| running_normal | 39.900 |
| running_high | 32.100 |
| running_low | 22.400 |
| stopped | 4.800 |
| startup | 0.600 |
| shutdown | 0.300 |

## Sensor-glitch events (test split)

| subtype | events |
|---|---|
| dropout | 27 |
| spike | 50 |
| stuck | 23 |

## Plots

- plots/01_normal_pump_modes.png
- plots/02_event_timeline_all_pumps.png
- plots/03_test_pump_1_PUMP_06_events.png
- plots/03_test_pump_2_PUMP_08_events.png
- plots/04_glitch_transient_recovery_zoom.png
- plots/05_fault_signature_heatmap.png
