"""Kalman filter template for the IMU + GNSS homework.

State: x = [px, py, pz, vx, vy, vz] (position and velocity, world frame).

Implement the two methods marked TODO in KalmanFilter:
  * predict(a_world, dt): runs on every IMU sample
  * update(z): runs when a GNSS fix arrives

Data loading is in euroc_common.py. Do not change it, so your results are
comparable with imu_baseline.py.

Run:
    python kalman_template.py --mav0 data/V1_01_easy/mav0
Until the TODOs are done, the script stops with NotImplementedError.
"""
import argparse
from pathlib import Path

import numpy as np

from euroc_common import Dataset, ate_rmse, load_dataset, rpe_rmse

MAX_TIME_S = 25.0
Q_SCALE = 1e-3   # process noise, try at least 3 values
R_SCALE = 0.01   # measurement noise, try at least 3 values

#Q_SCALE = 1e-5; R_SCALE = 0.01
#Q_SCALE = 1e-1; R_SCALE = 0.01
#Q_SCALE = 1e-3;  R_SCALE = 0.0001
#Q_SCALE = 1e-3; R_SCALE = 1

class KalmanFilter:
    def __init__(self, x0: np.ndarray, P0: np.ndarray, Q: np.ndarray, R: np.ndarray):
        """
        x0 : (6,)   initial state [px, py, pz, vx, vy, vz]
        P0 : (6,6)  initial covariance (uncertainty of x0)
        Q  : (6,6)  process noise covariance (how much we distrust the motion model)
        R  : (3,3)  measurement noise covariance (how much we distrust the GNSS fix)
        """
        self.x = x0.astype(float).copy()
        self.P = P0.astype(float).copy()
        self.Q = Q
        self.R = R
        # We observe only position, so H picks the first three state components.
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])

    def predict(self, a_world: np.ndarray, dt: float) -> None:
        """Time update.

        a_world : (3,) acceleration in world frame, gravity removed [m/s^2]
        dt      : time step [s]

        TODO 1: build the state transition matrix F and the input matrix B for
                the motion model (see lecture 6). Then update:
                  x <- F x + B u   (u = a_world)
                  P <- F P F^T + Q
        """
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        B = np.vstack([0.5 * dt**2 * np.eye(3), dt * np.eye(3)])
        self.x = F @ self.x + B @ a_world
        self.P = F @ self.P @ F.T +self.Q

    def update(self, z: np.ndarray) -> None:
        """Measurement update.

        z : (3,) measured position [m]

        TODO 2: compute the innovation y, its covariance S, the Kalman gain K,
                and correct the state and covariance:
                  y = z - H x
                  S = H P H^T + R
                  K = P H^T S^-1
                  x <- x + K y
                  P <- (I - K H) P
        """
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P


def run_filter(kf: KalmanFilter, data: Dataset) -> np.ndarray:
    """Predict on every IMU step, update on every GNSS fix. Returns positions (N,3)."""
    est = np.zeros((len(data.t), 3))
    est[0] = kf.x[:3]
    fix_map = {int(i): k for k, i in enumerate(data.fix_idx)}
    for i in range(1, len(data.t)):
        dt = data.t[i] - data.t[i - 1]
        kf.predict(data.a_world[i - 1], dt)
        if i in fix_map:
            kf.update(data.fix_pos[fix_map[i]])
        est[i] = kf.x[:3]
    return est


def main() -> None:
    parser = argparse.ArgumentParser(description="Kalman filter homework template")
    parser.add_argument("--mav0", type=Path, required=True)
    args = parser.parse_args()

    data = load_dataset(args.mav0, MAX_TIME_S)
    kf = KalmanFilter(
        x0=np.r_[data.p0, data.v0],
        P0=np.eye(6),
        Q=np.eye(6) * Q_SCALE,
        R=np.eye(3) * R_SCALE,
    )
    est = run_filter(kf, data)
    print(f"Kalman  ATE: {ate_rmse(est, data.gt_pos):.3f} m | "
          f"RPE: {rpe_rmse(est, data.gt_pos, data.t):.3f} m")


if __name__ == "__main__":
    main()
