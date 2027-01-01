"""Monocular visual odometry with a heuristic IMU-based scale (EuRoC MAV).

Usage:
    python mono_vo_baseline.py --mav0 data/V1_01_easy/mav0

The trajectory from a single camera has no metric scale. The result is compared with
ground truth after a Sim(3) (similarity) alignment, which also reports the scale factor.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

MIN_FEATURES = 15          # minimum tracked features per frame pair
MIN_INLIERS = 10           # minimum RANSAC inliers to accept the essential matrix
MIN_IMU_DISP_M = 0.01      # below this IMU displacement, use the default step
STEP_MIN_M = 0.01          # lower clip for the step length [m]
STEP_MAX_M = 0.5           # upper clip for the step length [m]
STEP_DEFAULT_M = 0.02      # step length when IMU displacement is negligible [m]


def load_intrinsics(sensor_yaml: Path) -> np.ndarray:
    """3x3 camera matrix from EuRoC cam0 sensor.yaml (intrinsics: fu, fv, cu, cv)."""
    if not sensor_yaml.exists():
        raise FileNotFoundError(f"Missing camera calibration: {sensor_yaml}")
    with sensor_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    fu, fv, cu, cv = data["intrinsics"]
    return np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])


def load_imu(path: Path, t0_ns: int) -> pd.DataFrame:
    """Read IMU CSV. Columns: timestamp [ns], gyro xyz [rad/s], accel xyz [m/s^2]."""
    df = pd.read_csv(path)
    df.columns = ["t_ns", "gx", "gy", "gz", "ax", "ay", "az"]
    df["t"] = (df["t_ns"] - t0_ns) * 1e-9
    return df


def load_gt(path: Path, t0_ns: int) -> pd.DataFrame:
    """Read ground truth position on the same time origin as the IMU."""
    raw = pd.read_csv(path)
    return pd.DataFrame({
        "t": (raw.iloc[:, 0] - t0_ns) * 1e-9,
        "x": raw.iloc[:, 1], "y": raw.iloc[:, 2], "z": raw.iloc[:, 3],
    })


def load_cam_index(cam_csv: Path, img_dir: Path, t0_ns: int, max_t: float) -> list[tuple[float, Path]]:
    """Return (time, image path) pairs for cam0 frames inside [0, max_t]."""
    df = pd.read_csv(cam_csv)
    frames = []
    for t_ns, name in zip(df.iloc[:, 0], df.iloc[:, 1]):
        t = (int(t_ns) - t0_ns) * 1e-9
        path = img_dir / str(name).strip()
        if 0.0 <= t <= max_t and path.exists():
            frames.append((t, path))
    return frames


def integrate_imu_window(imu: pd.DataFrame, t_start: float, t_end: float,
                         g_vec: np.ndarray) -> np.ndarray:
    """Double-integrate accelerometer over a window. Returns the displacement vector."""
    sub = imu[(imu["t"] >= t_start) & (imu["t"] <= t_end)]
    if len(sub) < 2:
        return np.zeros(3)
    t_arr = sub["t"].to_numpy()
    acc = sub[["ax", "ay", "az"]].to_numpy()
    vel = np.zeros(3)
    dp = np.zeros(3)
    for i in range(1, len(t_arr)):
        dt = max(t_arr[i] - t_arr[i - 1], 1e-6)
        vel = vel + (acc[i - 1] - g_vec) * dt
        dp = dp + vel * dt
    return dp


def estimate_visual_step(gray_prev: np.ndarray, gray_curr: np.ndarray, k_mat: np.ndarray):
    """Relative rotation and unit translation between two frames.

    Pipeline: Shi-Tomasi corners -> pyramidal Lucas-Kanade -> essential matrix (RANSAC)
    -> pose recovery. Returns (R_rel, t_rel, number_of_inliers), or (None, None, n).
    """
    pts_prev = cv2.goodFeaturesToTrack(gray_prev, maxCorners=400, qualityLevel=0.01, minDistance=12)
    if pts_prev is None or len(pts_prev) < MIN_FEATURES:
        return None, None, 0

    pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_curr, pts_prev, None)
    if pts_curr is None or status is None:
        return None, None, 0

    mask = status.reshape(-1) == 1
    p1, p2 = pts_prev[mask], pts_curr[mask]
    if len(p1) < MIN_FEATURES:
        return None, None, len(p1)

    e_mat, inlier_mask = cv2.findEssentialMat(p1, p2, k_mat, method=cv2.RANSAC,
                                              prob=0.999, threshold=1.0)
    if e_mat is None or inlier_mask is None:
        return None, None, len(p1)

    inliers = int(np.sum(inlier_mask))
    if inliers < MIN_INLIERS:
        return None, None, inliers

    _, r_rel, t_rel, _ = cv2.recoverPose(e_mat, p1, p2, k_mat)
    return r_rel, t_rel.reshape(3), inliers


def umeyama_alignment(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity transform (scale, rotation, translation) minimising ||s R src + t - dst||.

    Reference: S. Umeyama, IEEE TPAMI, 1991.
    """
    n = src.shape[0]
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - mu_src, dst - mu_dst

    cov = dst_c.T @ src_c / n
    u, d, vt = np.linalg.svd(cov)
    correction = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        correction[2, 2] = -1.0
    rot = u @ correction @ vt

    scale = np.trace(np.diag(d) @ correction) / (np.sum(src_c ** 2) / n)
    trans = mu_dst - scale * rot @ mu_src
    return float(scale), rot, trans


def position_rmse(a: np.ndarray, b: np.ndarray) -> float:
    """RMSE of 3D position error between two (N, 3) arrays."""
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Monocular VO baseline for the visual navigation homework")
    parser.add_argument("--mav0", type=Path, required=True,
                        help="path to the mav0 folder of an EuRoC sequence")
    parser.add_argument("--max-time", type=float, default=25.0,
                        help="use only the first N seconds (default: 25)")
    parser.add_argument("--out-dir", type=Path, default=Path("results"),
                        help="folder for the output plot")
    args = parser.parse_args()

    mav0 = args.mav0
    k_mat = load_intrinsics(mav0 / "cam0" / "sensor.yaml")

    imu_path = mav0 / "imu0" / "data.csv"
    t0_ns = int(pd.read_csv(imu_path, nrows=1).iloc[0, 0])
    imu = load_imu(imu_path, t0_ns)
    imu = imu[imu["t"] <= args.max_time].reset_index(drop=True)

    gt = load_gt(mav0 / "state_groundtruth_estimate0" / "data.csv", t0_ns)
    gt = gt[(gt["t"] >= 0.0) & (gt["t"] <= args.max_time)].reset_index(drop=True)

    frames = load_cam_index(mav0 / "cam0" / "data.csv", mav0 / "cam0" / "data", t0_ns, args.max_time)
    if len(frames) < 2:
        raise RuntimeError("Not enough frames in cam0/data")

    # Gravity in the sensor frame, averaged while the platform is nearly static
    g_init = imu[imu["t"] <= 0.5][["ax", "ay", "az"]].mean().to_numpy()

    t_first = frames[0][0]
    gt_start = np.array([np.interp(t_first, gt["t"], gt[c]) for c in ("x", "y", "z")])

    pos = gt_start.copy()          # VO position in its own (unscaled) frame
    rot_world_cam = np.eye(3)      # camera orientation in the VO frame

    vo_times = [t_first]
    vo_pos = [pos.copy()]
    inlier_counts = []

    prev_t, prev_path = frames[0]
    prev_gray = cv2.imread(str(prev_path), cv2.IMREAD_GRAYSCALE)

    for curr_t, curr_path in frames[1:]:
        curr_gray = cv2.imread(str(curr_path), cv2.IMREAD_GRAYSCALE)
        if curr_gray is None:
            continue

        r_rel, t_rel, n_inliers = estimate_visual_step(prev_gray, curr_gray, k_mat)
        dp_imu = integrate_imu_window(imu, prev_t, curr_t, g_init)

        if r_rel is not None and t_rel is not None:
            imu_norm = float(np.linalg.norm(dp_imu))
            scale = float(np.clip(imu_norm, STEP_MIN_M, STEP_MAX_M)) if imu_norm > MIN_IMU_DISP_M else STEP_DEFAULT_M
            # recoverPose returns x_curr = R x_prev + t, so the camera centre moves by -R^T t
            step_in_prev_cam = -(r_rel.T @ t_rel) * scale
            pos = pos + rot_world_cam @ step_in_prev_cam
            rot_world_cam = rot_world_cam @ r_rel.T
        else:
            # Visual tracking failed; fall back to the IMU displacement
            pos = pos + dp_imu

        vo_times.append(curr_t)
        vo_pos.append(pos.copy())
        inlier_counts.append(n_inliers)
        prev_t, prev_gray = curr_t, curr_gray

    vo_times_arr = np.array(vo_times)
    vo_pos_arr = np.array(vo_pos)
    gt_interp = np.column_stack([np.interp(vo_times_arr, gt["t"], gt[c]) for c in ("x", "y", "z")])

    scale_s, rot_al, trans_al = umeyama_alignment(vo_pos_arr, gt_interp)
    vo_aligned = (scale_s * (rot_al @ vo_pos_arr.T)).T + trans_al
    ate = position_rmse(vo_aligned, gt_interp)

    print(f"Scale factor from Sim(3) alignment: {scale_s:.3f}")
    print(f"ATE RMSE after Sim(3) alignment: {ate:.3f} m")
    print(f"Mean RANSAC inliers per step: {np.mean(inlier_counts) if inlier_counts else 0:.1f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(gt_interp[:, 0], gt_interp[:, 1], label="Ground truth", lw=2)
    axes[0].plot(vo_aligned[:, 0], vo_aligned[:, 1], label="Monocular VO (Sim(3) aligned)", lw=1.8)
    axes[0].set_title("XY trajectory")
    axes[0].set_xlabel("X [m]")
    axes[0].set_ylabel("Y [m]")
    axes[0].axis("equal")
    axes[0].grid(True)
    axes[0].legend()

    if inlier_counts:
        axes[1].plot(vo_times_arr[1:], inlier_counts, lw=1.2)
        axes[1].set_title("RANSAC inliers per frame step")
        axes[1].set_xlabel("Time [s]")
        axes[1].set_ylabel("Inlier count")
        axes[1].grid(True)

    plt.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "mono_vo.png"
    plt.savefig(out_file, dpi=150)
    print(f"Plot saved to {out_file}")
    plt.show()


if __name__ == "__main__":
    main()