"""Day 23 · Robot · các hàm bạn viết (TODO 1-8).

Mỗi TODO là một hàm nhỏ (5-20 dòng). ``tracker.py`` (given) gọi các hàm này theo đúng
vòng lặp tracking-by-detection: predict → (bù chuyển động camera) → cost → gán → update →
vòng đời. Chạy test của từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước trong file này
* Box ảnh: ``[x1, y1, x2, y2]`` (pixel). Trạng thái KF của một track:
  ``x = [cx, cy, w, h, vcx, vcy, vw, vh]`` (tâm, kích thước, và vận tốc của chúng, px và px/s).
* Phép đo: ``z = [cx, cy, w, h]``, nên ``H = [I4 | 0]``.
* Cost càng nhỏ càng giống. ``INF_COST`` nghĩa là "cặp này bị gate loại, không được ghép".
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6

__all__ = ["kf_predict", "kf_update", "iou_cost", "associate", "lifecycle_step", "two_stage_associate",
           "fuse_appearance", "ema_update", "cmc_warp", "INF_COST"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict của Kalman filter với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái gồm ``n`` đại lượng vị trí rồi ``n`` vận tốc tương ứng: ``x = [p (n), v (n)]``.
    Mô hình: ``p' = p + v dt``, ``v' = v`` và một gia tốc trắng chưa biết, độ lệch chuẩn
    ``sigma_a`` mỗi trục (discrete white-noise acceleration).

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,) trạng thái. P: (2n, 2n) hiệp phương sai. dt: bước thời gian (s).
        sigma_a: số hoặc mảng (n,) độ lệch chuẩn gia tốc mỗi trục.

    Returns:
        ``(x_pred, P_pred)``, mảng mới (không sửa ``x``, ``P`` đầu vào).
    """
    # >>> TODO 1
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    P_arr = np.asarray(P, dtype=float)
    n = len(x_arr) // 2
    dt_f = float(dt)
    I_n = np.eye(n, dtype=float)
    Z_n = np.zeros((n, n), dtype=float)
    F = np.block([[I_n, dt_f * I_n], [Z_n, I_n]])
    G = np.vstack([0.5 * (dt_f ** 2) * I_n, dt_f * I_n])
    sig = np.broadcast_to(np.asarray(sigma_a, dtype=float), (n,))
    Q = G @ np.diag(sig ** 2) @ G.T
    x_pred = F @ x_arr
    P_pred = F @ P_arr @ F.T + Q
    return x_pred, P_pred
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H):
    """Bước update: trộn dự đoán với phép đo theo độ bất định của từng bên.

    * innovation ``y = z - H x``, ``S = H P H^T + R``, gain ``K = P H^T S^-1``
    * ``x' = x + K y``
    * dạng Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T`` (luôn đối xứng, xác định dương)
    * ``NIS = y^T S^-1 y``: nếu bộ lọc trung thực, trung bình NIS ≈ số chiều của z.

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    P_arr = np.asarray(P, dtype=float)
    z_arr = np.asarray(z, dtype=float).reshape(-1)
    R_arr = np.asarray(R, dtype=float)
    H_arr = np.asarray(H, dtype=float)
    y = z_arr - H_arr @ x_arr
    S = H_arr @ P_arr @ H_arr.T + R_arr
    S_inv_y = np.linalg.solve(S, y)
    K = np.linalg.solve(S.T, H_arr @ P_arr.T).T
    x_new = x_arr + K @ y
    I_dim = np.eye(len(x_arr), dtype=float)
    IKH = I_dim - K @ H_arr
    P_new = IKH @ P_arr @ IKH.T + K @ R_arr @ K.T
    nis = float(y @ S_inv_y)
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def iou_cost(track_boxes, det_boxes, min_iou=0.2):
    """Ma trận cost ``1 - IoU`` giữa box dự đoán của track và box detection, có gate.

    ``IoU = diện tích giao / diện tích hợp``. Cặp có ``IoU < min_iou`` nhận ``INF_COST``.

    Args:
        track_boxes: (T, 4). det_boxes: (D, 4). Box ``[x1, y1, x2, y2]``.

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    a = np.asarray(track_boxes, dtype=float).reshape(-1, 4)
    b = np.asarray(det_boxes, dtype=float).reshape(-1, 4)
    T, D = len(a), len(b)
    if T == 0 or D == 0:
        return np.zeros((T, D), dtype=float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.where(union > 0.0, inter / np.maximum(union, np.finfo(float).eps), 0.0)
    return np.where(iou >= min_iou, 1.0 - iou, INF_COST)
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp: lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột đó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép (đó là gate).

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``: ``matches`` là list ``(row, col)``
        tăng dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    c = np.asarray(cost, dtype=float)
    n_rows, n_cols = c.shape
    matches: list[tuple[int, int]] = []
    if n_rows > 0 and n_cols > 0:
        if method == "hungarian":
            gated = np.where(c <= max_cost, c, INF_COST)
            rows, cols = linear_sum_assignment(gated)
            for r, col in zip(rows, cols):
                if c[r, col] <= max_cost:
                    matches.append((int(r), int(col)))
        elif method == "greedy":
            work = c.copy()
            while True:
                idx = int(np.argmin(work))
                r, col = divmod(idx, n_cols)
                if work[r, col] > max_cost or not np.isfinite(work[r, col]):
                    break
                matches.append((int(r), int(col)))
                work[r, :] = np.inf
                work[:, col] = np.inf
        else:
            raise ValueError(f"unknown method: {method!r}")
    matches.sort(key=lambda pair: pair[0])
    used_r = {r for r, _ in matches}
    used_c = {col for _, col in matches}
    unmatched_rows = [r for r in range(n_rows) if r not in used_r]
    unmatched_cols = [col for col in range(n_cols) if col not in used_c]
    return matches, unmatched_rows, unmatched_cols
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=30):
    """Cập nhật vòng đời của một track sau một khung (sửa tại chỗ và trả lại ``track``).

    ``track`` có ``state`` ∈ {"tentative", "confirmed", "deleted"}, ``hits`` (số lần được ghép)
    và ``time_since_update`` (số khung liên tiếp không được ghép).

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; track "tentative" đủ ``n_init``
      lần ghép thì thành "confirmed".
    * Không được ghép: ``time_since_update += 1``; track "tentative" bị xoá ngay (DeepSORT);
      track "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"
    else:
        track["time_since_update"] += 1
        if track["state"] == "tentative":
            track["state"] = "deleted"
        elif track["state"] == "confirmed" and track["time_since_update"] > max_age:
            track["state"] = "deleted"
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.6, low=0.1, method="hungarian",
                        max_cost_1=0.8, max_cost_2=0.5):
    """Ghép hai tầng kiểu ByteTrack: detection điểm thấp vẫn có giá trị.

    1. Tầng 1: mọi track trong ``track_idx`` với detection có ``score >= high``,
       gate ``max_cost_1``.
    2. Tầng 2: track còn lại của tầng 1 với detection ``low <= score < high``, gate chặt hơn
       ``max_cost_2`` (detection điểm thấp dễ là nhiễu, nên chỉ nhận khi rất khớp).
    3. Detection điểm thấp không được ghép thì bỏ (không sinh track mới).

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.
        track_idx: list chỉ số track tham gia. det_scores: (D,) điểm của mọi detection.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc (không phải chỉ số
        trong list con); ``matches`` là list ``(track, det)``.
    """
    # >>> TODO 6
    tracks = [int(t) for t in track_idx]
    scores = np.asarray(det_scores, dtype=float).reshape(-1)
    high_dets = [int(j) for j in np.nonzero(scores >= high)[0]]
    low_dets = [int(j) for j in np.nonzero((scores >= low) & (scores < high))[0]]

    if tracks and high_dets:
        m1, ur1, uc1 = associate(cost_fn(tracks, high_dets), method=method, max_cost=max_cost_1)
    else:
        m1, ur1, uc1 = [], list(range(len(tracks))), list(range(len(high_dets)))

    matches = [(tracks[i], high_dets[j]) for i, j in m1]
    rem_tracks = [tracks[i] for i in ur1]
    unmatched_high_dets = [high_dets[j] for j in uc1]

    if rem_tracks and low_dets:
        m2, ur2, _ = associate(cost_fn(rem_tracks, low_dets), method=method, max_cost=max_cost_2)
    else:
        m2, ur2 = [], list(range(len(rem_tracks)))

    matches.extend((rem_tracks[i], low_dets[j]) for i, j in m2)
    unmatched_tracks = [rem_tracks[i] for i in ur2]
    matches.sort(key=lambda pair: tracks.index(pair[0]))
    return matches, unmatched_tracks, unmatched_high_dets
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
def fuse_appearance(iou_c, track_emb, det_emb, proximity=0.5, app_thresh=0.25):
    """Trộn cost vị trí (1 - IoU) với cost ngoại hình theo luật của BoT-SORT.

    ``d_app = 1 - cos(track_emb, det_emb)`` (vector đã chuẩn hoá độ dài 1).
    * ``d_app`` bị đặt = 1 (vô dụng) khi ``d_app > app_thresh`` **hoặc** ``iou_c > proximity``
      (hai box ở quá xa nhau thì không tin ngoại hình);
    * còn lại ``d_app = d_app / 2``;
    * ``cost = min(iou_c, d_app)``. Giữ ``INF_COST`` của ``iou_c`` nếu gate IoU đã loại cặp đó.

    Args:
        iou_c: (T, D) cost từ TODO 3. track_emb: (T, E). det_emb: (D, E).
    """
    # >>> TODO 7
    ic = np.asarray(iou_c, dtype=float)
    te = np.asarray(track_emb, dtype=float)
    de = np.asarray(det_emb, dtype=float)
    if ic.size == 0:
        return ic.copy()
    d_app = 1.0 - (te @ de.T)
    bad = (d_app > app_thresh) | (ic > proximity)
    d_eff = np.where(bad, 1.0, 0.5 * d_app)
    fused = np.minimum(ic, d_eff)
    return np.where(ic >= INF_COST, INF_COST, fused)
    # <<< TODO 7


def ema_update(track_emb, det_emb, alpha=0.9):
    """Cập nhật đặc trưng ngoại hình của track: ``e = alpha e + (1 - alpha) f``, rồi chuẩn hoá.

    Track chưa có đặc trưng (``track_emb is None``) lấy ``det_emb``. Kết quả luôn được chuẩn hoá về độ dài 1,
    kể cả lần đầu. (Thuộc TODO 7.)
    """
    # >>> TODO 7b
    f = np.asarray(det_emb, dtype=float).reshape(-1)
    f_norm = np.linalg.norm(f)
    f_u = f / f_norm if f_norm > 0 else f.copy()
    if track_emb is None:
        return f_u
    e = np.asarray(track_emb, dtype=float).reshape(-1)
    mixed = alpha * e + (1.0 - alpha) * f_u
    m_norm = np.linalg.norm(mixed)
    return mixed / m_norm if m_norm > 0 else mixed
    # <<< TODO 7b


# ----------------------------------------------------------------------------- TODO 8
def cmc_warp(x, Hmat):
    """Bù chuyển động camera: dời tâm box dự đoán theo homography ``Hmat`` (3x3).

    Robot quay → cả ảnh trượt ngang. ``Hmat`` (cho sẵn, từ yaw odometry) biến điểm ảnh khung
    trước sang khung này. Dời tâm ``(cx, cy)`` theo ``Hmat`` (toạ độ thuần nhất, chia cho
    thành phần thứ ba); giữ nguyên ``w, h`` và vận tốc. Trả trạng thái mới, không sửa ``x``.

    Đây là phép **xấp xỉ chỉ dời tâm** (đủ cho cú quay nhỏ mỗi khung). BoT-SORT dời cả trạng thái và
    hiệp phương sai theo phép biến đổi ảnh ước lượng từ feature; ở đây yaw lấy từ odometry.
    """
    # >>> TODO 8
    out = np.asarray(x, dtype=float).copy()
    H = np.asarray(Hmat, dtype=float)
    p = H @ np.array([out[0], out[1], 1.0], dtype=float)
    out[0] = p[0] / p[2]
    out[1] = p[1] / p[2]
    return out
    # <<< TODO 8


# ============================================================================= BONUS (không bắt buộc)
def reid_lookup(gallery, det_emb, max_dist=0.15):
    """BONUS · Re-ID dài hạn: người ra khỏi khung hình rồi quay lại có lấy lại được ID cũ không?

    ``gallery`` là list ``(track_id, emb)`` của các track "confirmed" đã bị xoá gần đây (đặc trưng EMA,
    độ dài 1). Tìm phần tử có ``1 - cos(emb, det_emb)`` nhỏ nhất; trả ``track_id`` nếu khoảng cách đó
    ``<= max_dist``, ngược lại ``None``. Bật bằng ``Config(appearance=True, reid_memory=...)``.
    Cảnh báo: hai người mặc giống nhau sẽ bị nhận nhầm. Đo cả IDSW lẫn HOTA trước khi kết luận.
    """
    # >>> BONUS
    if not gallery:
        return None
    f = np.asarray(det_emb, dtype=float).reshape(-1)
    fn = np.linalg.norm(f)
    if fn > 0:
        f = f / fn
    best_id = None
    best_dist = float("inf")
    for tid, emb in gallery:
        e = np.asarray(emb, dtype=float).reshape(-1)
        en = np.linalg.norm(e)
        if en > 0:
            e = e / en
        dist = float(1.0 - np.dot(e, f))
        if dist < best_dist:
            best_dist = dist
            best_id = tid
    return best_id if best_dist <= max_dist else None
    # <<< BONUS
