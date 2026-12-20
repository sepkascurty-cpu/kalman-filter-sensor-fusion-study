#!/usr/bin/env python3
"""
Kalman filter sensor-fusion study.

Question: a GPS-like sensor reports a moving object's position once per
second, but every reading is off by a few metres of random noise. How much
better can we estimate the true position if, instead of trusting each
reading blindly, we also model *how the object moves*?

Three estimators are compared on the same simulated track:
  1. Raw measurement      -- trust the sensor completely.
  2. Moving average (5)   -- smooth the last five readings.
  3. Kalman filter        -- predict from a motion model, then correct
                             with the measurement, weighted by how much
                             each source is trusted (the Kalman gain).

Pure standard library. Run:
    python3 kalman_filter.py              # main comparison table
    python3 kalman_filter.py --sweep      # sensitivity to noise settings
    python3 kalman_filter.py --trace      # first 15 steps, step by step
"""

from __future__ import annotations

import argparse
import math
import random
import statistics


# --------------------------------------------------------------------------
# Simulation of the "real world" we are trying to estimate
# --------------------------------------------------------------------------

def simulate_track(steps: int = 600, dt: float = 1.0,
                   meas_std: float = 4.0, accel_std: float = 0.35,
                   seed: int = 42) -> tuple[list[float], list[float], list[float]]:
    """Constant-velocity object with small random accelerations.

    Returns (true_position, true_velocity, noisy_measurement) per step.
    The estimator never sees the true values -- only the measurements.
    """
    rng = random.Random(seed)
    pos, vel = 0.0, 8.0            # starts at 0 m, moving 8 m/s
    true_pos, true_vel, meas = [], [], []
    for _ in range(steps):
        accel = rng.gauss(0.0, accel_std)     # unmodelled pushes
        vel += accel * dt
        pos += vel * dt
        true_pos.append(pos)
        true_vel.append(vel)
        meas.append(pos + rng.gauss(0.0, meas_std))
    return true_pos, true_vel, meas


# --------------------------------------------------------------------------
# The three estimators
# --------------------------------------------------------------------------

def moving_average(meas: list[float], window: int = 5) -> list[float]:
    out = []
    for i in range(len(meas)):
        lo = max(0, i - window + 1)
        out.append(statistics.fmean(meas[lo:i + 1]))
    return out


class KalmanFilter1D:
    """State = [position, velocity]. Motion model: position += velocity*dt.

    Two knobs decide everything:
      q -- process noise: how much we distrust our own motion model
           (the object may accelerate in ways we did not predict).
      r -- measurement noise variance: how much we distrust the sensor.
    The Kalman gain K = P / (P + r) is computed fresh every step and is
    the optimal blend weight between prediction and measurement.
    """

    def __init__(self, dt: float = 1.0, q: float = 0.5, r: float = 16.0):
        self.dt, self.q, self.r = dt, q, r
        self.x = [0.0, 0.0]                    # [position, velocity]
        self.P = [[100.0, 0.0], [0.0, 100.0]]  # big initial uncertainty
        self.last_gain = 0.0

    def step(self, z: float) -> float:
        dt = self.dt
        # --- Predict: roll the motion model one step forward -----------
        self.x = [self.x[0] + self.x[1] * dt, self.x[1]]
        # P = F P F^T + Q,  F = [[1, dt], [0, 1]]
        (a, b), (c, d) = self.P
        self.P = [[a + dt * (c + b) + dt * dt * d + self.q, b + dt * d],
                  [c + dt * d, d + self.q * 0.25]]

        # --- Update: blend prediction with the measurement --------------
        innovation = z - self.x[0]             # surprise in the reading
        s = self.P[0][0] + self.r              # total expected variance
        k = [self.P[0][0] / s, self.P[1][0] / s]   # Kalman gain
        self.last_gain = k[0]
        self.x = [self.x[0] + k[0] * innovation,
                  self.x[1] + k[1] * innovation]
        # P = (I - K H) P,  H = [1, 0]
        (a, b), (c, d) = self.P
        self.P = [[(1 - k[0]) * a, (1 - k[0]) * b],
                  [c - k[1] * a, d - k[1] * b]]
        return self.x[0]


def run_kalman(meas: list[float], q: float = 0.5,
               r: float = 16.0) -> tuple[list[float], float]:
    kf = KalmanFilter1D(q=q, r=r)
    estimates = [kf.step(z) for z in meas]
    return estimates, kf.last_gain


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def rmse(estimate: list[float], truth: list[float], skip: int = 20) -> float:
    """Root-mean-square error in metres, skipping the warm-up steps."""
    pairs = list(zip(estimate[skip:], truth[skip:]))
    return math.sqrt(statistics.fmean((e - t) ** 2 for e, t in pairs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true",
                        help="sensitivity to q (model trust) and sensor noise")
    parser.add_argument("--trace", action="store_true",
                        help="print the first 15 steps in detail")
    args = parser.parse_args()

    true_pos, _, meas = simulate_track()

    if args.trace:
        kf = KalmanFilter1D()
        print(f"{'step':>4} {'true':>9} {'measured':>9} {'kalman':>9} {'gain K':>7}")
        for i, z in enumerate(meas[:15]):
            est = kf.step(z)
            print(f"{i:>4} {true_pos[i]:>9.2f} {z:>9.2f} {est:>9.2f} "
                  f"{kf.last_gain:>7.3f}")
        return

    if args.sweep:
        print("Sensitivity to q (how much the filter distrusts its own model)")
        print(f"{'q':>8} {'Kalman RMSE (m)':>16}")
        for q in (0.001, 0.01, 0.05, 0.12, 0.5, 2.0, 10.0):
            est, _ = run_kalman(meas, q=q)
            print(f"{q:>8} {rmse(est, true_pos):>16.3f}")
        print()
        print("Same filter, worse sensor (measurement std grows)")
        print(f"{'sensor std (m)':>15} {'raw RMSE':>10} {'kalman RMSE':>12}")
        for std in (1.0, 2.0, 4.0, 8.0, 16.0):
            tp, _, m = simulate_track(meas_std=std)
            est, _ = run_kalman(m, r=std ** 2)
            print(f"{std:>15} {rmse(m, tp):>10.3f} {rmse(est, tp):>12.3f}")
        return

    raw = rmse(meas, true_pos)
    avg = rmse(moving_average(meas), true_pos)
    kal, gain = run_kalman(meas)
    kal_rmse = rmse(kal, true_pos)

    print("Track: 600 steps, 1 Hz, sensor noise std = 4.0 m, seed = 42")
    print(f"{'estimator':<22} {'RMSE (m)':>9} {'vs raw':>8}")
    print(f"{'raw measurement':<22} {raw:>9.3f} {'--':>8}")
    print(f"{'moving average (5)':<22} {avg:>9.3f} {raw / avg:>7.2f}x")
    print(f"{'kalman filter':<22} {kal_rmse:>9.3f} {raw / kal_rmse:>7.2f}x")
    print(f"\nSteady-state Kalman gain K = {gain:.3f} "
          f"(each new reading moves the estimate {gain:.0%} of the way "
          f"toward itself; the motion model carries the rest)")


if __name__ == "__main__":
    main()
