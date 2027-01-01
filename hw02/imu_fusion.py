"""IMU-only dead reckoning and a fixed-gain GNSS correction (EuRoC MAV).

Usage:
    python imu_baseline.py --mav0 data/V1_01_easy/mav0

This is the reference for comparison with kalman_template.py. The fixed-gain
correction is NOT a Kalman filter: the gains are constants, not covariances.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from euroc_common import Dataset, ate_rmse, load_dataset, rpe_rmse

MAX_TIME_S = 25.0
POS_GAIN = 0.25   # fixed correction gain for position
VEL_GAIN = 0.05   # fixed correction gain for velocity


def integrate_imu(data: Dataset, use_fixes: bool) -> np.ndarray:
    """Double-integrate world-frame acceleration. Returns positions (N, 3).

    If use_fixes is True, at each GNSS fix the position and velocity are nudged
    towards the fix with the constant gains above.
    """
    n = len(data.t)
    pos = np.zeros((n, 3))
    pos[0] = data.p0
    vel = data.v0.copy()
    fix_map = {int(i): k for k, i in enumerate(data.fix_idx)}

    for i in range(1, n):
        dt = max(data.t[i] - data.t[i - 1], 1e-6)
        vel = vel + data.a_world[i - 1] * dt
        pos[i] = pos[i - 1] + vel * dt

        if use_fixes and i in fix_map:
            err = data.fix_pos[fix_map[i]] - pos[i]
            pos[i] += POS_GAIN * err
            vel += VEL_GAIN * err
    return pos


def main() -> None:
    parser = argparse.ArgumentParser(description="IMU baseline for the sensor fusion homework")
    parser.add_argument("--mav0", type=Path, required=True,
                        help="path to the mav0 folder of an EuRoC sequence")
    parser.add_argument("--out-dir", type=Path, default=Path("results"),
                        help="folder for the output plot")
    args = parser.parse_args()

    data = load_dataset(args.mav0, MAX_TIME_S)
    pos_imu = integrate_imu(data, use_fixes=False)
    pos_fix = integrate_imu(data, use_fixes=True)

    print(f"Pure IMU    -> ATE: {ate_rmse(pos_imu, data.gt_pos):.3f} m | "
          f"RPE: {rpe_rmse(pos_imu, data.gt_pos, data.t):.3f} m")
    print(f"IMU + GNSS  -> ATE: {ate_rmse(pos_fix, data.gt_pos):.3f} m | "
          f"RPE: {rpe_rmse(pos_fix, data.gt_pos, data.t):.3f} m")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(data.gt_pos[:, 0], data.gt_pos[:, 1], label="Ground truth", lw=2)
    axes[0].plot(pos_fix[:, 0], pos_fix[:, 1], label="IMU + simulated GNSS", lw=1.8)
    axes[0].plot(pos_imu[:, 0], pos_imu[:, 1], label="Pure IMU", ls="--", lw=1.5)
    axes[0].set_title("XY trajectory")
    axes[0].set_xlabel("X [m]")
    axes[0].set_ylabel("Y [m]")
    axes[0].axis("equal")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(data.t, np.linalg.norm(pos_imu - data.gt_pos, axis=1), label="Pure IMU", ls="--")
    axes[1].plot(data.t, np.linalg.norm(pos_fix - data.gt_pos, axis=1), label="IMU + simulated GNSS")
    axes[1].set_title("Position error vs time")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Error [m]")
    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "imu_baseline.png"
    plt.savefig(out_file, dpi=150)
    print(f"Plot saved to {out_file}")
    plt.show()


if __name__ == "__main__":
    main()