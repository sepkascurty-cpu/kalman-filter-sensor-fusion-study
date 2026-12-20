# Kalman Filter Sensor Fusion — Estimating a Moving Target from Noisy Readings

![Domain](https://img.shields.io/badge/domain-control%20%26%20estimation-blue)
![Language](https://img.shields.io/badge/language-Python%203-yellow)
![Dependencies](https://img.shields.io/badge/dependencies-none%20(stdlib)-green)
![Type](https://img.shields.io/badge/type-mini--research-purple)

> **TL;DR** — A GPS-like sensor reports a moving object's position once per second, but every reading is off by about ±4 m of random noise. Trusting each reading gives an error of **4.00 m RMSE**. Smoothing with a 5-point moving average is far *worse* (**24.37 m**) because it lags behind a moving target. A Kalman filter — which predicts where the object should be from a motion model, then blends that prediction with each reading — cuts the error to **2.31 m**, a **42% reduction**, using nothing but the same noisy readings.

![Architecture](architecture.svg)

## 1. The question

Every navigation system faces the same dilemma: sensors are noisy, but the thing being tracked moves in a somewhat predictable way. A phone's GPS dot jumps around even when you stand still; a drone's altitude reading jitters; a car's wheel-speed sensor stutters.

So: **how much accuracy do we gain by modelling the motion, instead of just trusting or smoothing the sensor?** And how sensitive is that gain to getting the model's trust settings wrong?

Think of it like catching a ball with your eyes half-closed. You do not react to each blurry glimpse alone — your brain predicts the ball's arc and only *corrects* that prediction with each glimpse. The Kalman filter is that idea, made into arithmetic. It was published by Rudolf Kálmán in 1960 and famously helped navigate the Apollo spacecraft to the Moon.

## 2. Background, in plain words

Three ideas are enough to follow everything below:

- **State** — what we want to know but cannot measure directly. Here it is two numbers: *position* and *velocity*. The sensor only reports position, yet the filter also estimates velocity, because velocity is what lets it predict the next position.
- **Uncertainty (covariance, P)** — how unsure the filter is about its own state. It grows while predicting (the object may have accelerated unexpectedly) and shrinks when a measurement arrives.
- **Kalman gain (K)** — the blend weight, recomputed every step. If the sensor is trusted more than the prediction, K is close to 1 and the estimate jumps to the reading. If the prediction is trusted more, K is small and readings only nudge the estimate. K is not a hand-tuned constant: it is the *optimal* weight given the two noise levels, which is the whole point of the algorithm.

Two settings describe the noise:

| Symbol | Meaning | Plain-words version |
|---|---|---|
| `q` | process noise | "How much might the object surprise my motion model each second?" |
| `r` | measurement noise variance | "How wrong is each sensor reading, typically?" (here std = 4 m, so `r = 16`) |

## 3. How it works

Each second, the filter runs a two-step loop:

```
PREDICT   position += velocity × dt        (roll the motion model forward)
          uncertainty grows by q           (the world may have surprised us)

UPDATE    innovation = reading − predicted position     (the surprise)
          K = P / (P + r)                  (who do we trust more?)
          position += K × innovation       (blend, don't jump)
          velocity += K_v × innovation     (a persistent surprise means
                                            we misjudged the speed, too)
          uncertainty shrinks              (a measurement just landed)
```

The subtle part is the velocity correction: if readings keep arriving ahead of the prediction, the filter concludes the object is faster than it thought and raises its velocity estimate — even though velocity was never measured. That is sensor fusion in miniature: one noisy channel, plus a model, yields two estimated quantities.

## 4. Method

`kalman_filter.py` (pure standard library, deterministic seed) simulates:

- **Ground truth:** an object starting at 0 m moving at 8 m/s, with small random accelerations (std 0.35 m/s²) the estimator cannot see — 600 steps at 1 Hz.
- **Sensor:** true position + Gaussian noise, std 4.0 m.
- **Estimators compared on identical readings:** raw measurement, 5-point moving average, and the Kalman filter (`q = 0.5`, `r = 16`).
- **Metric:** RMSE in metres over steps 20–600 (the first 20 steps are warm-up, while the filter's initial uncertainty settles).
- **Robustness:** the headline comparison was repeated over 20 different random seeds; sensitivity sweeps vary `q` and the sensor noise.

```bash
python3 kalman_filter.py            # headline comparison
python3 kalman_filter.py --sweep    # sensitivity to q and sensor noise
python3 kalman_filter.py --trace    # first 15 steps, gain settling down
```

## 5. Findings

### 5.1 Modelling motion beats trusting — and smoothing — the sensor

| Estimator | RMSE (m) | vs raw |
|---|---:|---:|
| Raw measurement | 4.003 | — |
| Moving average (5) | 24.369 | 0.16× (6× worse) |
| **Kalman filter** | **2.313** | **1.73× better (−42%)** |

Over 20 seeds the result is stable: Kalman **2.309 ± 0.142 m** vs raw **3.993 ± 0.122 m**.

The moving average failure is the most instructive number in the table. Averaging the last five readings of an object moving ~9 m/s means reporting where it was ~2 seconds ago — an ~18 m systematic lag that dwarfs the 4 m of noise it removes. **Smoothing trades noise for lag; on a moving target, lag is the bigger enemy.** The Kalman filter avoids the trade because its prediction step moves the estimate forward with the object, so blending never pulls it backwards in time.

### 5.2 The gain settles into a trust ratio

The trace shows K starting at 0.926 (the filter knows nothing, so it almost fully trusts the first reading) and decaying to a steady state of **0.367**: each new reading moves the estimate 37% of the way toward itself, and the motion model carries the remaining 63%. Nobody chose 37% — it falls out of `q` and `r`.

### 5.3 Trusting your model too much is the dangerous direction

| `q` (model distrust) | Kalman RMSE (m) |
|---:|---:|
| 0.001 | 12.333 |
| 0.01 | 5.459 |
| 0.05 | 3.168 |
| 0.12 | 2.587 |
| **0.5** | **2.313** |
| 2.0 | 2.512 |
| 10.0 | 3.009 |

The curve is asymmetric. Setting `q` too *large* (distrusting the model, leaning on the sensor) degrades gracefully toward the raw error. Setting `q` too *small* (over-trusting the model) is catastrophic: at `q = 0.001` the filter barely listens to readings, cannot learn the true velocity, and ends up **3× worse than the raw sensor**. An overconfident model is worse than no model.

### 5.4 The worse the sensor, the more the model helps

| Sensor std (m) | Raw RMSE | Kalman RMSE | Improvement |
|---:|---:|---:|---:|
| 1 | 1.001 | 0.770 | 1.30× |
| 2 | 2.002 | 1.342 | 1.49× |
| 4 | 4.003 | 2.313 | 1.73× |
| 8 | 8.007 | 3.896 | 2.05× |
| 16 | 16.014 | 6.451 | 2.48× |

With a good sensor there is little to fix. With a terrible one, the motion model carries most of the estimate and the relative gain grows — which is why Kalman filters shine in cheap-sensor robotics and phone navigation, where the hardware is deliberately inexpensive.

## 6. Code sample

The whole filter is ~35 lines. The heart of it:

```python
def step(self, z):                       # z = one noisy reading
    # Predict
    self.x = [self.x[0] + self.x[1] * self.dt, self.x[1]]
    # ... uncertainty P grows by q ...

    # Update
    innovation = z - self.x[0]           # surprise in the reading
    k = self.P[0][0] / (self.P[0][0] + self.r)   # Kalman gain
    self.x[0] += k * innovation          # blend, don't jump
    self.x[1] += k_v * innovation        # ... and fix the velocity too
    return self.x[0]
```

See [`kalman_filter.py`](kalman_filter.py) for the full simulation, the moving-average baseline, and the sweeps behind every table above.

## 7. Best practices

- **Set `r` from the sensor datasheet, tune `q` on logged data.** `r` is measurable; `q` absorbs everything your model misses, so it is the knob you sweep (Section 5.3).
- **Err toward larger `q`.** The penalty curve is asymmetric — a slightly distrustful filter degrades gracefully, an overconfident one diverges.
- **Initialise P large, not zero.** A large initial uncertainty makes the filter trust early readings and converge in a few steps (K starts at 0.93 here); P = 0 would make it ignore the sensor forever.
- **Watch the innovation.** In production, a sudden run of large innovations means the model or sensor broke (wheel slip, GPS multipath) — it is a free fault detector.
- **Never smooth a moving signal with a plain moving average** unless you compensate the lag; Section 5.1 is what happens.

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Estimate lags behind on turns/acceleration | `q` too small — model over-trusted | Raise `q`; add acceleration to the state |
| Estimate is as jittery as the raw sensor | `q` too large or `r` understated | Lower `q`; measure the real sensor std |
| Estimate drifts away and never recovers | P collapsed (initialised ~0) or a biased sensor | Initialise P large; estimate/remove sensor bias |
| Works in simulation, diverges on hardware | Noise is not Gaussian (outliers, dropouts) | Gate outliers by innovation size; handle missing readings by predict-only steps |

## 9. Limitations

- **Linear, Gaussian world.** The classic Kalman filter assumes linear motion and bell-curve noise. Real turning vehicles need the Extended/Unscented variants (EKF/UKF); real GPS has outliers and correlated errors.
- **One dimension, one sensor.** Production fusion (e.g. GPS + IMU + wheel odometry) uses the same loop with a bigger state and one update per sensor — the principle is identical, the bookkeeping is not.
- **Tuned on the same simulation family.** `q = 0.5` was selected on this track model; the 20-seed check guards against seed luck, not against a differently-behaving real object.
- **No bias estimation.** A sensor with a constant offset would pull the estimate off by a fraction of that offset; real systems add bias states.

## 10. References

- Kálmán, R. E. (1960). *A New Approach to Linear Filtering and Prediction Problems.* Journal of Basic Engineering, 82(1), 35–45.
- Welch, G. & Bishop, G. (2006). *An Introduction to the Kalman Filter.* UNC-Chapel Hill, TR 95-041.
- Labbe, R. *Kalman and Bayesian Filters in Python* (open-source textbook) — https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python
- Simon, D. (2006). *Optimal State Estimation.* Wiley.
