"""Day 23 · AV · các hàm bạn viết (TODO 1-7, bonus ORU).

``tracker.py`` (given) gọi các hàm này trong vòng lặp tracking-by-detection: predict → cost
Mahalanobis có gate → gán → update → vòng đời. Chạy test từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước
* Trạng thái mỗi track (hệ world, m và m/s): ``x = [px, py, vx, vy]``.
* Phép đo LiDAR (đã đổi sang hệ world): ``z = [px, py]``, nên ``H = [[1,0,0,0],[0,1,0,0]]``.
* Cost càng nhỏ càng giống; ``INF_COST`` = bị gate loại.
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6
H_POS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

__all__ = ["kf_predict", "kf_update", "mahalanobis_cost", "associate", "lifecycle_step", "two_stage_associate",
           "nis_check", "CHI2_95", "oru_reupdate", "INF_COST", "H_POS"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái ``x = [p (n), v (n)]``. ``p' = p + v dt``, ``v' = v`` cộng một gia tốc trắng
    chưa biết, độ lệch chuẩn ``sigma_a`` mỗi trục (discrete white-noise acceleration):

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,). P: (2n, 2n). dt: s. sigma_a: số hoặc (n,) (m/s^2).

    Returns:
        ``(x_pred, P_pred)`` (mảng mới, không sửa đầu vào).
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
def kf_update(x, P, z, R, H=H_POS):
    """Bước update: trộn dự đoán và phép đo theo độ bất định.

    * ``y = z - H x``, ``S = H P H^T + R``, ``K = P H^T S^-1``, ``x' = x + K y``
    * Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T``
    * ``NIS = y^T S^-1 y`` (bộ lọc trung thực: trung bình ≈ số chiều của z = 2)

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
    # K = P H^T S^-1  <=>  K^T = S^-1 H P
    K = np.linalg.solve(S.T, H_arr @ P_arr.T).T
    x_new = x_arr + K @ y
    I_dim = np.eye(len(x_arr), dtype=float)
    IKH = I_dim - K @ H_arr
    P_new = IKH @ P_arr @ IKH.T + K @ R_arr @ K.T
    nis = float(y @ S_inv_y)
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def mahalanobis_cost(xs, Ps, zs, Rs, gate=9.21, H=H_POS):
    """Ma trận khoảng cách Mahalanobis bình phương ``d2[i, j] = y^T S^-1 y`` có gate χ².

    Với track ``i`` (dự đoán ``xs[i]``, ``Ps[i]``) và detection ``j`` (``zs[j]``, ``Rs[j]``):
    ``y = z_j - H x_i``, ``S = H P_i H^T + R_j``. Cặp có ``d2 > gate`` nhận ``INF_COST``.
    ``gate = 9.21`` là phân vị 99 % của χ² 2 bậc tự do: một detection đúng của track này rơi
    ngoài gate chỉ 1 % số lần, nếu bộ lọc trung thực.

    Args:
        xs: (T, 4). Ps: (T, 4, 4). zs: (D, 2). Rs: (D, 2, 2).

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    xs_arr = np.asarray(xs, dtype=float)
    Ps_arr = np.asarray(Ps, dtype=float)
    zs_arr = np.asarray(zs, dtype=float)
    Rs_arr = np.asarray(Rs, dtype=float)
    H_arr = np.asarray(H, dtype=float)
    T = len(xs_arr)
    D = len(zs_arr)
    cost = np.empty((T, D), dtype=float)
    if T == 0 or D == 0:
        return np.zeros((T, D), dtype=float)
    for i in range(T):
        hx = H_arr @ xs_arr[i]
        hph = H_arr @ Ps_arr[i] @ H_arr.T
        for j in range(D):
            y = zs_arr[j] - hx
            S = hph + Rs_arr[j]
            d2 = float(y @ np.linalg.solve(S, y))
            cost[i, j] = d2 if d2 <= gate else INF_COST
    return cost
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột của nó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép.

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``; ``matches`` là list ``(row, col)`` tăng
        dần theo ``row``; hai list còn lại tăng dần.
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
def lifecycle_step(track, matched, n_init=3, max_age=10):
    """Cập nhật vòng đời một track sau một khung (sửa tại chỗ, trả lại ``track``).

    ``state`` ∈ {"tentative", "confirmed", "deleted"}; ``hits``; ``time_since_update``.

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; "tentative" đủ ``n_init`` lần → "confirmed".
    * Không được ghép: ``time_since_update += 1``; "tentative" bị xoá ngay;
      "confirmed" bị xoá khi ``time_since_update > max_age``.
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
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.5, low=0.1, method="hungarian",
                        gate_1=9.21, gate_2=5.99):
    """Ghép hai tầng kiểu ByteTrack.

    1. Mọi track trong ``track_idx`` với detection ``score >= high`` (gate ``gate_1``).
    2. Track còn lại với detection ``low <= score < high`` (gate chặt hơn ``gate_2``,
       5.99 = χ² 95 %, 2 bậc tự do).
    3. Detection điểm thấp không được ghép thì bỏ.

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc.
    """
    # >>> TODO 6
    tracks = [int(t) for t in track_idx]
    scores = np.asarray(det_scores, dtype=float).reshape(-1)
    high_dets = [int(j) for j in np.nonzero(scores >= high)[0]]
    low_dets = [int(j) for j in np.nonzero((scores >= low) & (scores < high))[0]]

    if tracks and high_dets:
        m1, ur1, uc1 = associate(cost_fn(tracks, high_dets), method=method, max_cost=gate_1)
    else:
        m1, ur1, uc1 = [], list(range(len(tracks))), list(range(len(high_dets)))

    matches = [(tracks[i], high_dets[j]) for i, j in m1]
    rem_tracks = [tracks[i] for i in ur1]
    unmatched_high_dets = [high_dets[j] for j in uc1]

    if rem_tracks and low_dets:
        m2, ur2, _ = associate(cost_fn(rem_tracks, low_dets), method=method, max_cost=gate_2)
    else:
        m2, ur2 = [], list(range(len(rem_tracks)))

    matches.extend((rem_tracks[i], low_dets[j]) for i, j in m2)
    unmatched_tracks = [rem_tracks[i] for i in ur2]
    matches.sort(key=lambda pair: tracks.index(pair[0]))
    return matches, unmatched_tracks, unmatched_high_dets
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
CHI2_95 = {1: (0.000982, 5.024), 2: (0.0506, 7.378), 3: (0.216, 9.348), 4: (0.484, 11.143)}
"""Hai đầu của khoảng 95 % (phân vị 2.5 % và 97.5 %) của χ² theo số bậc tự do (given)."""


def nis_check(nis, dof=2):
    """Bộ lọc có nhất quán không? Tóm tắt các giá trị NIS của mọi lần update.

    Nếu nhiễu thật đúng như ``Q``, ``R`` bộ lọc giả định (và mỗi phép đo được ghép đúng vật), mỗi NIS là
    một mẫu χ² với ``dof`` bậc tự do: trung bình ≈ ``dof`` và khoảng 95 % số mẫu nằm trong ``CHI2_95[dof]``.
    Trong tracker, NIS chỉ tính trên các cặp **đã qua gate và được ghép**, nên hơi lệch thấp (gate 9.21
    cắt đuôi: trung bình còn ≈ 1.9 thay vì 2) và ghép nhầm làm nó lệch cao. Vì vậy ngưỡng kết luận
    rộng ±20 %. ``dof`` nhận 1–4. ``frac_in_95`` của mảng rỗng là nan.

    Returns:
        dict ``mean``, ``frac_in_95`` (tỉ lệ mẫu trong khoảng 95 %), ``verdict``:
        ``"overconfident"`` nếu ``mean > 1.2 * dof`` (bộ lọc tự tin hơn thực tế: Q hoặc R quá nhỏ),
        ``"underconfident"`` nếu ``mean < 0.8 * dof`` (quá thận trọng: Q hoặc R quá lớn),
        còn lại ``"consistent"``. Mảng rỗng: ``mean`` = nan, ``verdict`` = ``"no data"``.
    """
    # >>> TODO 7
    arr = np.asarray(nis, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "frac_in_95": float("nan"), "verdict": "no data"}
    lo, hi = CHI2_95[int(dof)]
    mean_val = float(np.mean(arr))
    frac = float(np.mean((arr >= lo) & (arr <= hi)))
    if mean_val > 1.2 * dof:
        verdict = "overconfident"
    elif mean_val < 0.8 * dof:
        verdict = "underconfident"
    else:
        verdict = "consistent"
    return {"mean": mean_val, "frac_in_95": frac, "verdict": verdict}
    # <<< TODO 7


# ============================================================================= BONUS (không bắt buộc)
def oru_reupdate(x_last, P_last, z_last, z_new, gap, dt, sigma_a, R, H=H_POS):
    """BONUS · Observation-centric re-update (OC-SORT): sửa trạng thái sau một quãng bị che.

    Bật bằng ``Config(oru=True)``. Đo xem nó có giúp trong kịch bản này không, đừng giả định.

    Track mất phép đo ``gap`` bước (từ lúc ghép lần cuối với ``z_last`` tới bây giờ, ghép với
    ``z_new``). Trong quãng đó bộ lọc chỉ predict, nên vận tốc cũ trôi đi. ORU quay lại trạng
    thái đã lưu ngay sau lần update cuối (``x_last``, ``P_last``) và chạy lại ``gap`` bước,
    mỗi bước predict rồi update với một **phép đo ảo** nằm trên đoạn thẳng từ ``z_last`` tới
    ``z_new``: ``z_i = z_last + (z_new - z_last) * i / gap`` với ``i = 1..gap`` (bước cuối chính
    là ``z_new``). Dùng ``R`` cho mọi bước.

    Returns:
        ``(x, P)`` sau bước cuối.
    """
    # >>> BONUS
    x = np.asarray(x_last, dtype=float).copy()
    P = np.asarray(P_last, dtype=float).copy()
    z0 = np.asarray(z_last, dtype=float).reshape(-1)
    z1 = np.asarray(z_new, dtype=float).reshape(-1)
    g = int(gap)
    for i in range(1, g + 1):
        x, P = kf_predict(x, P, dt, sigma_a)
        zi = z0 + (z1 - z0) * (i / g)
        x, P, _ = kf_update(x, P, zi, R, H=H)
    return x, P
    # <<< BONUS
