# Day 23 · Báo cáo · nhánh AV

- Họ tên: Nguyễn Bá Thành
- MSSV: 2A202603499
- Nhánh chính: AV (có làm thêm đầy đủ nhánh phụ Robot ở mục `# Nhánh phụ` cuối báo cáo)
- Môi trường chạy: `python 3.11.9 · numpy 2.4.6 · Windows AMD64` (CPU `12th Gen Intel(R) Core(TM) i7-12700H`)
- Dùng AI thế nào (nếu có): Sử dụng trợ lý AI (Antigravity) để trao đổi khái niệm toán học của bộ lọc Kalman rời rạc (discrete white-noise acceleration, cập nhật hiệp phương sai dạng Joseph, thống kê $\chi^2$ của NIS), kiểm tra điều kiện biên khi lọc gate trước Hungarian, đối chiếu bảng số liệu `results.json` / `results/*.csv` và kiểm lỗi trình bày báo cáo. Toàn bộ mã nguồn trong `solution.py` và ý nghĩa từng số liệu đã được tự kiểm chứng qua `pytest` và `verify.py --rerun`.

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): `24 passed in 4.83s` (bao gồm toàn bộ test của TODO 1–7 và 2 test của phần Bonus `oru_reupdate`).

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): TODO 4 (`associate` với phương pháp `"hungarian"`) kết hợp với TODO 6 (`two_stage_associate`) là chỗ dễ mắc lỗi tinh vi nhất. Lỗi đầu tiên dễ gặp là gọi `linear_sum_assignment(cost)` trên ma trận gốc rồi mới lọc bỏ các cặp có `cost > max_cost`, khiến thuật toán tối ưu toàn cục chọn một cặp vi phạm gate (ví dụ trên ma trận `[[0.49, 0.51], [0.0, 0.49]]` với `max_cost = 0.5`, giải trực tiếp sẽ chọn `(0, 1)` và `(1, 0)` rồi xoá `(0, 1)`, làm mất oan một cặp hợp lệ thay vì ghép đủ `(0, 0)` và `(1, 1)`). Cách sửa dứt điểm là thay mọi ô `cost > max_cost` bằng `INF_COST` (`1e6`) **trước** khi đưa vào `linear_sum_assignment`, đồng thời ở TODO 6 phải ánh xạ chính xác chỉ số cục bộ của tập con `rem_tracks` / `low_dets` về chỉ số gốc.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`):

> Tôi đoán trên tuning (normal), HOTA cao nhất ở vùng sigma_a trung bình-cao (khoảng 2 đến 4 m/s^2) và r_scale = 2.0 (hoặc 3.0), vì trong mưa rain=0.6, xe máy lượn ngang và bị che một phần làm nhiễu đo thực tế lớn hơn sigma_nominal datasheet và mô hình CV bị lệch gia tốc; ở mặc định (1.0, 1.0) bộ lọc sẽ overconfident (NIS_mean >> 2) khiến gate chi-square 9.21 loại nhầm phép đo đúng.

Bảng đối chiếu cấu hình mặc định và cấu hình được chọn (từ `src/av/results.json` → `A`, mật độ `normal`, trung bình 4 seed tuning `[422877, 132333, 729446, 721553]` và 4 seed eval `[736308, 591967, 101156, 835632]`):

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | `σa 1 · σR×1` (`sigma_a=1.0, r_scale=1.0`) | 0.4686 | 0.4093 | 2.7785 |
| chọn | `σa 4 · σR×3` (`sigma_a=4.0, r_scale=3.0`) | 0.6385 | 0.6013 | 0.5488 |

*(Các chỉ số đi kèm trên `eval, normal, trung bình 4 seed`: cấu hình mặc định đạt `IDF1 0.4442`, `MOTA 0.4849`, `IDSW 58.5`, `RMSE_pos 0.2492 m`; cấu hình chọn `σa 4 · σR×3` tăng vọt lên `IDF1 0.6949`, `MOTA 0.6445`, giảm `IDSW` hơn 7 lần xuống còn `8.0`, với `RMSE_pos 0.2772 m`).*

- **NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 2 (số chiều phép đo): bộ lọc tự tin quá, chưa đủ, hay vừa?**
  Với phép đo vị trí 2 chiều $z = [p_x, p_y]^T$ ($\text{dof} = 2$), một bộ lọc có mô hình nhiễu Gauss khớp thực tế sẽ cho kỳ vọng $\mathbb{E}[\text{NIS}] \approx 2.0$ (ngưỡng `consistent` trong `nis_check` là $[1.6, 2.4]$). Ở cấu hình mặc định `σa 1 · σR×1`, `NIS_mean` là `2.6635` (tuning, normal) và `2.7785` (eval, normal) $> 2.4$ → **`overconfident` (quá tự tin)**, dù thực tế các cặp có $d^2 > 9.21$ đã bị cổng $\chi^2_{0.99}(2)$ cắt bỏ đuôi phải (nếu không bị cắt đuôi bởi gate thì NIS thật còn lớn hơn rất nhiều!). Ngược lại, ở cấu hình chọn theo HOTA `σa 4 · σR×3`, `NIS_mean` giảm xuống chỉ còn `0.5315` (tuning, normal) và `0.5488` (eval, normal) $< 1.6$ → **`underconfident` (chưa đủ tự tin / quá thận trọng)**.
  Gate và việc ghép cặp tác động hai chiều lên `NIS_mean`: (1) **Gate $\chi^2 = 9.21$ cắt cụt phần đuôi lớn**, làm `NIS_mean` quan sát được luôn bị kéo thấp xuống (với phân phối $\chi^2(2)$ chuẩn, cắt tại $9.21$ làm kỳ vọng giảm từ $2.0$ xuống $\approx 1.90$; khi bộ lọc overconfident, những cú lượn gấp của xe máy có $d^2 > 9.21$ bị loại thẳng nên không được ghi vào NIS mà biến thành đứt track `IDSW = 58.5`); (2) **Ghép nhầm sang vật khác hoặc bóng ma** ở gần rìa gate lại bơm các giá trị $d^2$ lớn vào danh sách NIS. Sở dĩ HOTA chọn ô `underconfident` (`NIS_mean = 0.5488`) thay vì ô có NIS gần 2 nhất (`σa 8 · σR×1` có `NIS_mean = 2.2588`, HOTA tuning chỉ đạt `0.5514`, hoặc `σa 1 · σR×2` có `NIS_mean = 1.1930`, HOTA tuning `0.5402`) là vì sai lệch thực tế có **đuôi rất nặng và phi Gauss** (xe máy đổi làn/lượn hình sin, xe buýt phanh $2.4\text{ m/s}^2$, tâm LiDAR nhảy khi bị che một phần). Phóng đại $Q$ và $R$ ($\sigma_a=4, r_{\text{scale}}=3 \Rightarrow R$ nhân $9$) làm ma trận $S = H P H^T + R$ phình to, mở rộng mặt cắt mét của cổng $y^T S^{-1} y \le 9.21$ để giữ không bị rớt các trường hợp cực đoan ở đuôi phân phối, đổi lại ở đại đa số các khung bình thường xe đi đều thì $S$ lớn hơn sai số thật nhiều lần, kéo `NIS_mean` tụt xuống `0.55`.

- **So hai ô của lưới A có cùng tỉ lệ q / r (hoặc σa / σR): HOTA và NIS có thay đổi không? Giải thích.**
  So hai cấu hình có **cùng tỉ lệ** $\sigma_a / r_{\text{scale}} = 2.0$ trên `tuning, normal, trung bình 4 seed`:
  - Ô 1: `σa 2 · σR×1` ($\sigma_a = 2.0, r_{\text{scale}} = 1.0$) → `HOTA 0.5040`, `IDF1 0.5689`, `IDSW 29.25`, `RMSE_pos 0.2555`, `NIS_mean 2.5863` (`overconfident`).
  - Ô 2: `σa 4 · σR×2` ($\sigma_a = 4.0, r_{\text{scale}} = 2.0$) → `HOTA 0.6284`, `IDF1 0.7175`, `IDSW 4.0`, `RMSE_pos 0.2580`, `NIS_mean 0.9215` (`underconfident`).
  *(Tương tự với cặp tỉ lệ $\sigma_a / r_{\text{scale}} = 1.0$: `σa 1 · σR×1` có `HOTA 0.4686, NIS_mean 2.6635` so với `σa 2 · σR×2` có `HOTA 0.5983, NIS_mean 1.0930` và `σa 3` là `σa 1 · σR×1` vs `σa 2 · σR×2`).*
  **Kết luận & cơ chế:** Khi nhân cả $\sigma_a$ và $\sigma_R$ lên $k = 2$ lần (tức cả $Q$ và $R$ cùng nhân $k^2 = 4$ lần, cùng với $P_0$ khởi tạo tỉ lệ theo $R$), ma trận hiệp phương sai dự đoán $P$ và hiệp phương sai tân sinh $S = H P H^T + R$ tăng tuyến tính gấp $k^2 = 4$ lần, trong khi **Kalman gain $K = P H^T S^{-1}$ không đổi** nếu cùng chuỗi phép đo! Tuy nhiên, **cả NIS lẫn HOTA đều thay đổi rất mạnh** vì khoảng cách Mahalanobis bình phương $d^2 = y^T S^{-1} y$ tỉ lệ nghịch với $k^2$ (giảm đi $\approx 4$ lần, kéo `NIS_mean` từ `2.5863` xuống `0.9215`), trong khi **ngưỡng cổng `gate = 9.21` được giữ cố định**. Do đó ở `σa 4 · σR×2`, bán kính chấp nhận tính bằng mét của cổng Mahalanobis rộng gấp đôi so với `σa 2 · σR×1`, không còn cắt nhầm các phép đo thật khi xe máy lượn hoặc mới ló ra sau xe buýt, làm `IDSW` giảm hơn 7 lần (`29.25` → `4.0`) và `HOTA` tăng vọt `+0.1244` (`0.5040` → `0.6284`).

- **Dự đoán đúng hay sai, ở điểm nào, và vì sao?**
  Dự đoán ban đầu **đúng hoàn toàn về cả vùng tham số tối ưu lẫn cơ chế vật lý**: (1) đúng rằng mặc định `(1.0, 1.0)` bị `overconfident` (`NIS_mean = 2.6635` trên tuning và `2.7785` trên eval $> 2.0$) làm cổng $\chi^2 = 9.21$ loại nhầm phép đo đúng (`IDSW` lên tới `40.25` trên tuning và `58.5` trên eval); và (2) đoán trúng vùng đạt đỉnh HOTA nằm ở `sigma_a = 4.0 m/s^2` và `r_scale = 3.0` (`HOTA 0.6385` trên tuning). Điểm đáng chú ý thêm sau khi xem số là tại cấu hình tối ưu HOTA này, `NIS_mean` không dừng ở gần `2.0` mà hạ xuống tận `0.5315–0.5488` vì bộ lọc tuyến tính Gauss phải chủ động khai báo phương sai rộng hơn mức trung bình để bao phủ các nhiễu phi Gauss ở đuôi (lượn làn, che khuất).

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`):

> Tôi đoán trên normal và dense, HOTA tăng mạnh nhất khi bật '+ ByteTrack 2 tầng' và khi chuyển từ Euclid cố định sang Mahalanobis, vì ByteTrack tầng 2 dùng detection điểm thấp (0.1-0.5) cứu các xe/xe máy bị che một phần sau xe buýt hoặc ở xa khỏi bị đứt track, còn Mahalanobis co giãn elip cổng theo hiệp phương sai P và R theo cự ly; Hungarian sẽ chỉ nhỉnh hơn greedy một chút ở normal và rõ hơn ở dense khi cặp xe máy song song tranh chấp cùng phép đo trong gate.

Bảng kết quả mọi bậc từ `src/av/results.json` → `B.eval_means` (trung bình 4 seed eval, chạy trên nền nhiễu đã chọn ở A là `sigma_a = 4.0, r_scale = 3.0`):

| bậc | HOTA eval normal | IDF1 (eval normal) | IDSW (eval normal) | HOTA eval dense |
|---|---:|---:|---:|---:|
| `Euclid 2 m · greedy · 1 tầng` | 0.5696 | 0.6653 | 10.25 | 0.5426 |
| `Mahalanobis · greedy · 1 tầng` | 0.5671 | 0.6624 | 11.25 | 0.5398 |
| `Mahalanobis · Hungarian · 1 tầng` | 0.5666 | 0.6620 | 11.75 | 0.5424 |
| `+ ByteTrack 2 tầng` *(chọn trên tuning)* | 0.6013 | 0.6949 | 8.00 | 0.5645 |
| `Euclid 2 m · Hungarian · 2 tầng` | 0.6116 | 0.7099 | 6.50 | 0.5612 |

*(Tham chiếu trên `tuning`: ở `normal`, 5 bậc lần lượt đạt HOTA `0.5795 → 0.5848 → 0.6070 → 0.6385 → 0.6299`; ở `dense` tuning đạt `0.5343 → 0.5335 → 0.5341 → 0.5705 → 0.5638`, nên runner chọn `+ ByteTrack 2 tầng`).*

- **Bậc tăng HOTA nhiều nhất và cơ chế:**
  Bậc tạo bước nhảy lớn nhất trên cả hai split và cả hai mật độ là **`+ ByteTrack 2 tầng`**: trên `eval, normal`, HOTA tăng **`+0.0347`** (từ `0.5666` ở `Mahalanobis · Hungarian · 1 tầng` lên `0.6013`), `IDF1` tăng `+0.0329` (`0.6620 → 0.6949`), `MOTA` tăng `+0.0551` (`0.5894 → 0.6445`), và `IDSW` giảm từ `11.75` xuống `8.00` (trên `tuning, normal` cũng tăng mạnh nhất `+0.0315` từ `0.6070` lên `0.6385`).
  **Cơ chế:** Trong kịch bản giờ cao điểm mưa `rain = 0.6`, các xe/xe máy ở xa hoặc bị che khuất một phần sau xe buýt/xe tải có điểm tin cậy rơi xuống vùng `[0.1, 0.5)` (do công thức `sc = 0.25 + 0.70*(1 - o) - 0.006*r - 0.12*bike`). Tracker 1 tầng vứt bỏ toàn bộ detection `< 0.5`, khiến track đang sống bị mất phép đo liên tiếp (`TP` eval normal chỉ đạt `1675.25`), trôi dự đoán và chết sau `max_age`. ByteTrack tận dụng các detection điểm thấp này ở **tầng 2** chỉ để nối tiếp các track `confirmed` chưa ghép được ở tầng 1 với cổng chặt hơn (`gate_2 = 5.99`, phân vị 95% của $\chi^2(2)$), và tuyệt đối không dùng chúng để mở track mới, nhờ đó cứu được thêm `158` TP mỗi seed (`TP` tăng lên `1833.25`, `DetA` tăng từ `0.5659` lên `0.6176`) mà `FP` chỉ tăng nhẹ từ `0.25` lên `2.0`.
  Ngược lại, bước chuyển từ **Euclid 2 m sang Mahalanobis** lại **không tạo đột phá như dự đoán ban đầu** (trên tuning normal tăng nhẹ `+0.0053`, còn trên eval normal ở 2 tầng `Euclid 2 m · Hungarian · 2 tầng` thậm chí đạt `HOTA 0.6116 > 0.6013` của Mahalanobis 2 tầng!). Lý do rất sâu sắc: sau thí nghiệm A, ta đã bơm `sigma_a = 4.0, r_scale = 3.0`, nên khi một track bị mất dấu vài bước, $P$ phình rất to khiến cổng Mahalanobis $d^2 \le 9.21$ mở rộng vượt xa $2\text{ m}$ (có thể tới $3\text{–}5\text{ m}$), đôi khi hút nhầm bóng ma mưa hoặc xe máy bên cạnh; trong khi cổng cứng `euclid_gate = 2.0 m` (tầng 2 là `1.6 m`) vô tình vừa khít với ngưỡng chấm điểm nuScenes ($d \le 2\text{ m}$) và khoảng cách an toàn giữa các làn xe.

- **Hungarian so với greedy: chênh bao nhiêu, và vì sao chỉ chừng đó (gợi ý: sau gate, mỗi hàng còn bao nhiêu ứng viên?):**
  So `Mahalanobis · Hungarian · 1 tầng` với `Mahalanobis · greedy · 1 tầng`: trên `eval, normal`, HOTA gần như trùng khít (`0.5666` so với `0.5671`, chênh `-0.0005`; `IDF1` là `0.6620` vs `0.6624`); trên `eval, dense`, Hungarian nhỉnh hơn **`+0.0026` HOTA** (`0.5424` vs `0.5398`) và giảm **`2.50` IDSW** (`15.25` vs `17.75`). (Riêng trên `tuning, normal`, Hungarian cao hơn `+0.0222` HOTA: `0.6070` vs `0.5848` do cứu được một tình huống tranh chấp của cặp xe máy song song mà không bị vướng nhiễu).
  **Vì sao chênh lệch nhỏ như vậy?** Luật giao thông `_resolve_traffic` giữ khoảng cách dọc và ngang giữa các xe nên các vật thể trong hệ toạ độ world 2D hầu hết tách biệt nhau vài mét. Sau bước cắt cổng (`gate`), **ma trận cost trở nên cực kỳ thưa: ở trên 95% số khung, mỗi hàng (track) chỉ có tối đa 1 detection hợp lệ lọt vào cổng** (các thành phần liên thông của đồ thị lưỡng phân có kích thước $1 \times 1$), nơi nghiệm tham lam (`greedy`) và nghiệm tối ưu toàn cục (`Hungarian`) là **hoàn toàn giống nhau**. Hungarian chỉ khác greedy trong vài khung hiếm hoi khi hai xe máy song song đi sát nhau $\approx 1\text{ m}$ và đổi thứ tự khiến 2 track cùng chia sẻ 2 detection trong giao của hai cổng.

- **`dense` có đổi kết luận không:**
  **Không đổi kết luận chính, nhưng làm lộ rõ tác dụng phụ về FP và IDSW.** Ở mật độ `dense` (16 xe máy thay vì 10), `+ ByteTrack 2 tầng` vẫn là cấu hình dẫn đầu tuyệt đối về `HOTA` (`0.5645` trên eval dense và `0.5705` trên tuning dense, vượt cả `Euclid 2 m · Hungarian · 2 tầng` là `0.5612` trên eval dense và `0.5638` trên tuning dense), tăng `+0.0221` HOTA so với bậc 1 tầng liền trước (`0.5424 → 0.5645`) và đạt `IDF1` cao nhất (`0.6620`). Tuy nhiên, trong dòng xe dày đặc, việc mở cổng Mahalanobis lớn kèm tầng 2 điểm thấp làm `FP` trên `eval, dense` tăng từ `5.5` lên `15.5` và `IDSW` tăng từ `15.25` lên `19.0` (so với `10.25` của Euclid 2 tầng), đồng thời khẳng định Hungarian có ích hơn greedy khi mật độ đông (`IDSW` giảm từ `17.75` xuống `15.25` ở bậc 1 tầng).

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`):

> Tôi đoán trên tuning (normal), HOTA và IDF1 cao hơn khi tăng max_age lên 40 bước (4 s) kết hợp n_init = 3, vì n_init = 1 sẽ xác nhận ngay bóng ma bụi nước và biển báo làm tăng vọt FP, còn max_age = 3 quá ngắn làm xoá track vừa khuất sau xe tải/xe buýt gây tăng IDSW; max_age = 40 giữ được track sống qua quãng bị che vài giây để nối lại đúng ID cũ.

- **Cấu hình chọn, FP và IDSW so với mặc định (eval):**
  Runner chọn **`n_init 1 · max_age 10`** (đạt HOTA cao nhất trên `tuning, normal` là `0.6667` so với mặc định `n_init 3 · max_age 10` đạt `0.6385`). Trên tập **`eval, normal` (trung bình 4 seed)**:
  - Mặc định `n_init 3 · max_age 10`: `HOTA 0.6013`, `DetA 0.6176`, `AssA 0.5886`, `IDF1 0.6949`, `MOTA 0.6445`, **`FP = 2.00`**, **`IDSW = 8.00`**.
  - Cấu hình chọn `n_init 1 · max_age 10`: `HOTA 0.6114` (`+0.0101`), `DetA 0.6453` (`+0.0277`), `AssA 0.5826` (`-0.0060`), `IDF1 0.6954` (`+0.0005`), `MOTA 0.6724` (`+0.0279`), nhưng **`FP` tăng gấp 10 lần lên `20.25`** (`+18.25`) và **`IDSW` tăng lên `13.50`** (`+5.50`).

- **Đánh đổi bạn thấy (`n_init` nhỏ thì ..., `max_age` dài thì ...):**
  - **Khi `n_init` nhỏ (`n_init = 1` so với `3` và `5`):** Mọi detection chưa ghép có `score >= new_thresh` (`0.6`) lập tức trở thành track `confirmed` ngay từ khung đầu tiên, không mất 2–4 khung chờ xác nhận. Nhờ vậy tracker bắt được ngay các xe mới vào vùng chấm 2–50 m hoặc vừa ló ra sau xe buýt (trên `eval, normal`, `TP` tăng mạnh thêm `103.25` khung từ `1833.25` lên `1936.50`, kéo `DetA` tăng `+0.0277` và thắng HOTA). Đổi lại, đúng như lo ngại về cơ chế, **cột biển báo bên đường** (có score trung bình $0.5 \pm 0.08$, xác suất xuất hiện $55\%$ nên thường xuyên vượt $0.6$ ở 1 khung đơn lẻ) và một số nhiễu điểm cao lập tức biến thành track `confirmed`, làm `FP` tăng vọt từ `2.0` lên `20.25` (trên tuning từ `1.0` lên `19.75`, còn với `n_init = 5` thì `FP` chỉ còn `0.5`), đồng thời các track ngắn hạn sinh ra dễ tranh chấp gây tăng `IDSW` (`8.0 → 13.5`).
  - **Khi `max_age` quá ngắn (`max_age = 3`, tức $0.3\text{ s}$) so với quá dài (`max_age = 40`, tức $4.0\text{ s}$):**
    - `max_age = 3` quá ngắn: chỉ cần mất phép đo 4 khung ($0.4\text{ s}$) do mưa hoặc khuất nhẹ là track bị xoá và phải cấp ID mới, làm HOTA trên tuning tụt mạnh từ `0.6385` xuống `0.5905` và `IDSW` tăng gần gấp 4 lần (`2.0 → 7.5` ở `n_init=3`).
    - `max_age = 40` **lại làm giảm HOTA chứ không tăng như dự đoán ban đầu** (ở `n_init = 3` trên tuning, HOTA giảm từ `0.6385` ở `max_age=10` xuống `0.6266` ở `max_age=40`, `FP` tăng vọt từ `1.0` lên `21.0` và `IDSW` tăng từ `2.0` lên `12.75`)! Lý do bác bỏ dự đoán ban đầu gồm hai cơ chế: (1) xe buýt dừng đón khách tới **7 giây + thời gian phanh/tăng tốc $\approx 9.5\text{ s}$ (70–95 bước)** nên `max_age = 40` ($4\text{ s}$) vẫn chưa đủ bắc cầu qua trọn quãng khuất hoàn toàn sau xe buýt; và (2) với `sigma_a = 4.0 m/s^2`, sau 20–40 bước chỉ `predict` mù (coast), vận tốc cũ trôi đi còn hiệp phương sai $P$ phình khổng lồ ($\sqrt{P_{xx}}$ lên tới hàng chục mét), khiến chiếc "track ma đang trôi" này mở một cổng Mahalanobis cực rộng **cướp nhầm detection của xe máy khác đi ngang qua** (gây bùng nổ `IDSW` lên `12.75`) và duy trì sống các track giả từ biển báo (`FP = 21.0`). Vì vậy `max_age = 10` ($1.0\text{ s}$) là điểm cân bằng tốt nhất.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` chạy trên 4 seed tuning (mật độ `normal`, cấu hình cuối `D oru-on`, từ `src/av/results/diagnose_tuning.csv`; tham chiếu trước D ở cấu hình `C` cũng có tổng 19 sự kiện rất sát):

| Seed | `id_changes` | `swap_0gap` | `gap_2_10` | `gap_11plus` | `bike` | `car_bus` | `pair_bikes` | `after_occlusion` | `lost_tracks` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `422877` | 6 | 1 | 3 | 2 | 5 | 1 | 0 | 0 | 397 |
| `132333` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 289 |
| `729446` | 9 | 4 | 3 | 2 | 9 | 0 | 0 | 0 | 415 |
| `721553` | 6 | 2 | 3 | 1 | 5 | 1 | 3 | 0 | 513 |
| **Tổng 4 seed** | **21** | **7** | **9** | **5** | **19** | **2** | **3** | **0** *(ở C: 1)* | **1614** |

- **Loại đổi ID nhiều nhất và giải thích:**
  Xét theo loại phương tiện, **90.5% số lần đổi ID xảy ra trên xe máy (`bike`: 19/21 lần, `car_bus` chỉ 2/21 lần)**. Xét theo khoảng mất dấu, nhóm chiếm nhiều nhất là **`gap_2_10` (9/21 lần, chiếm 42.9%)**, kế sát là **`swap_0gap` (7/21 lần, chiếm 33.3%)**, còn `gap_11plus` chỉ chiếm **5/21 lần (23.8%)**; cờ ngữ cảnh `pair_bikes` đi kèm **3 lần** (ở cấu hình C có thêm `1` sự kiện `after_occlusion` tại `seed 729446, t = 22.1 s, gap = 86 bước`).
  **Giải thích:** Xe máy có kích thước nhỏ (`1.9 × 0.7 m`), bị phạt xác suất phát hiện ($\times 0.92$), phạt điểm tin cậy (`-0.12`), cộng thêm nhiễu vị trí (`+0.05 m`) và **lượn ngang hình sin liên tục (`_weave`) kèm chuyển làn/tăng tốc**. Khi xe máy vừa khuất nhẹ hoặc rớt điểm xuống dưới `0.1` trong `2–10` bước (`gap_2_10`), mô hình vận tốc không đổi (CV) dự đoán xe tiếp tục bay thẳng theo tiếp tuyến cũ trong khi xe máy thực tế đã lượn sang bên; tới khi có phép đo lại hoặc có hai xe máy đi gần nhau (`swap_0gap`, `pair_bikes`), hai elip bất định chồng lấp lên nhau gây hoán đổi ID qua lại liên tiếp (ping-pong ID switch). Còn với `gap_11plus` (> 1.0 s, vượt `max_age = 10`), track cũ đã bị xoá nên khi xe xuất hiện lại bắt buộc sinh ID mới.

- **Một ví dụ cụ thể (seed, giây, ID cũ → ID mới) xem trong trình xem:**
  Từ `results/diagnose_tuning_events.csv` và trình xem 3D `results/view_tuning3_normal.html` (chạy bằng `python run_lab.py view --mssv 2A202603499 --index 3`, ứng với **`seed = 721553`**):
  - Tại **`t = 0.3 s` đến `t = 0.4 s`** (và lặp lại tại **`t = 5.4 s`**): cặp xe máy chạy song song **`actor 17` và `actor 18` (`kind = bike`, `pair_bike = True`)** đi sát nhau chỉ cách ngang $\approx 1.0\text{–}1.2\text{ m}$ với cùng vận tốc $8.0\text{ m/s}$. Ở `t = 0.3 s` (`gap_steps = 1`, `swap_0gap`), `actor 18` đang mang **`old_id = 4` bị đổi sang `new_id = 6`**; ngay khung kế tiếp `t = 0.4 s` (`gap_steps = 3`), `actor 17` từ **`old_id = 6` bị đổi ngược sang `new_id = 4`**, rồi tới `t = 5.4 s` (`gap_steps = 1`), `actor 17` lại bị tráo từ **`old_id = 4` sang `new_id = 6`**. Lúc đầu chuỗi (`t < 1 s`), vận tốc của các track mới khởi tạo còn bất định rất lớn ($P_{vv} = 10^2 I$) cộng với $R$ đã nhân $r_{\text{scale}}^2 = 9$, làm hai cổng Mahalanobis phủ trùm lên cả hai xe máy; chỉ cần một xe bị hụt detection 1–2 khung hoặc nhiễu đo đẩy lệch vài chục cm là Hungarian ghép chéo hai ID cho nhau.
  - Một ví dụ khác về mất dấu dài hạn trên `results/view_tuning2_normal.html` (**`seed = 729446`**): tại **`t = 8.3 s`**, xe máy `actor 10` sau `gap_steps = 45` ($4.5\text{ s} > \text{max\_age}=10$) đổi từ **`old_id = 10` sang `new_id = 12`**, rồi trong khoảng `t = 9.2 s .. 9.7 s` bị dao động qua lại `12 → 10 → 12 → 10 → 12` khi đi sát một track xe máy khác.

- **Tracker cần thêm thông tin gì để sửa lỗi này (không cần cài đặt):**
  Tracker hiện tại **chỉ nhìn thấy toạ độ điểm 2D `[px, py]` và `score`**, hoàn toàn mù về hình học hộp và ngữ nghĩa. Để triệt tiêu các lỗi trên, cần bổ sung:
  1. **Kích thước hộp 3D `(length, width, height)`, góc hướng `yaw` và nhãn lớp đối tượng (`class`: bike / car / bus)** từ detector LiDAR: không bao giờ ghép nhầm track `bike` với `car/bus`, đồng thời dùng hướng `yaw` thật của hộp để ràng buộc hướng vận tốc thay vì đoán vận tốc chỉ từ hiệu vị trí nhiễu.
  2. **Đặc trưng ngoại hình từ camera (2D/3D Re-ID embedding qua hợp nhất LiDAR–Camera):** phân biệt hai xe máy chạy song song cách nhau 1 m (màu áo, màu xe) và nhận diện lại đúng chiếc xe sau khi bị xe buýt che khuất hơn 7 giây (`gap > 70` bước, vượt xa giới hạn của dự đoán động học).
  3. **Mô hình chuyển động đa chế độ (IMM — Interacting Multiple Model: CV + CTRV/CA) hoặc bản đồ làn đường HD Map:** bám sát quỹ đạo lượn/chuyển làn và phanh dừng mà không cần bơm $\sigma_a = 4\text{ m/s}^2$ quá lớn cho mọi phương tiện.

## 6. Thí nghiệm D (mở)

- **Giả thuyết** (chép nguyên văn `predictions.D.text` trong `results.json`):

> Giả thuyết: bật oru=True (OC-SORT observation-centric re-update) trên nền C-chosen (max_age=10) sẽ chỉ thay đổi rất nhỏ HOTA và IDSW trên cả normal và dense, vì ORU chỉ kích hoạt khi track nối lại được sau gap 2..10 bước: với quãng ngắn 0.2-1.0 s đã có ByteTrack tầng 2 giữ track và sigma_a=4 m/s^2 nới P nhanh, trong khi các quãng che khuất dài sau xe buýt (gap > 11 bước) track đã bị xoá trước khi ORU kịp chạy.

- **Các lần thử trên tuning (nhãn, thay đổi, HOTA tuning) và vì sao chọn nhãn đã `--final`:**
  - Thử nghiệm nhãn **`oru-on`** với đúng một thay đổi chính là bật Observation-Centric Re-Update (`"oru": true`, cài đặt ở hàm Bonus `oru_reupdate`) trên nền cấu hình `C-chosen` (`sigma_a=4.0, r_scale=3.0, n_init=1, max_age=10, cost="mahalanobis", assoc="hungarian", byte=True`).
  - Kết quả trên **tuning (trung bình 4 seed)**: ở `normal`, `oru-on` đạt `HOTA 0.6651` (so với `C-chosen` `0.6667`, lệch `-0.0016`), nhưng **`AssA` tăng từ `0.6941` lên `0.6973`** (`+0.0032`) và `Frag` giảm từ `406.25` xuống `395.75`; ở `dense`, `oru-on` giữ nguyên `HOTA 0.5927` (`C-chosen` `0.5927`) và tăng nhẹ `IDF1` từ `0.6833` lên `0.6845`, `MOTA` từ `0.5554` lên `0.5560`, giảm `FP` từ `27.0` xuống `26.5`.
  - **Lý do chọn `oru-on` để chạy `--final`:** Đây là phép kiểm định trực tiếp và sạch nhất (đúng một khoá thay đổi duy nhất) cho giả thuyết về cơ chế tái cập nhật quỹ đạo ảo của OC-SORT (đồng thời hoàn thành yêu cầu thực nghiệm của mục Bonus AV), và số đo `AssA` / `Frag` trên tuning cho thấy ORU thực sự làm mượt lại vận tốc sau các quãng đứt ngắn.

- **Thay đổi (nội dung tệp JSON `src/av/configs/oru.json`):**

```json
{
  "oru": true
}
```

Bảng kết quả đối chiếu từ `src/av/results.json` → `D.final.means` (trung bình 4 seed trên mỗi split và mật độ):

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| `C-chosen` (`oru=False`) | 0.6667 | 0.5927 | 0.6114 | 0.5998 | 13.50 |
| `oru-on` (nhãn đã `--final`) | 0.6651 | 0.5927 | 0.6283 | 0.6039 | 15.00 |

*(Các chỉ số bổ sung rất đáng chú ý trên `eval`: ở `eval, normal`, `oru-on` nâng **`IDF1` từ `0.6954` lên `0.7287` (`+0.0333`)**, nâng `AssA` từ `0.5826` lên `0.6118` (`+0.0292`), giảm `FP` từ `20.25` xuống `18.25` và giảm `RMSE_pos` từ `0.2950` xuống `0.2915 m`; ở `eval, dense`, `oru-on` nâng `IDF1` từ `0.6948` lên `0.7027`, nâng `AssA` từ `0.5804` lên `0.5931`, và **giảm mạnh `IDSW` tới `28%` từ `33.00` xuống `23.75`**!)*

- **Kết luận và cơ chế:**
  Kết quả khớp với giả thuyết trên tập `tuning` (thay đổi nhỏ khi các quãng mất dấu ngắn ít xảy ra lệch vận tốc lớn), nhưng trên tập **`eval` lại mang lại cải thiện rõ rệt hơn dự kiến**: `HOTA` tăng **`+0.0169`** trên `eval, normal` (`0.6114 → 0.6283`) và **`+0.0041`** trên `eval, dense` (`0.5998 → 0.6039`), đặc biệt `IDF1` eval normal tăng `+0.0333` và `IDSW` eval dense giảm từ `33.00` xuống `23.75`.
  **Giải thích cơ chế:** Khi một xe máy đang lượn hoặc chuyển làn bị khuất `gap` bước ($2 \le \text{gap} \le 10$, tức $0.2\text{–}1.0\text{ s}$ — đúng nhóm lỗi lớn nhất `gap_2_10` chiếm 42.9% trong `diagnose`), bộ lọc KF chuẩn chỉ `predict` khiến vector vận tốc giữ nguyên hướng tiếp tuyến cũ trước lúc khuất; khi ghép lại được với phép đo mới $z_{\text{new}}$, một bước `kf_update` đơn lẻ với $R$ lớn ($r_{\text{scale}} = 3$) không kéo kịp vận tốc về hướng di chuyển thực sự trong quãng khuất và giữ hiệp phương sai $P$ còn phình to, làm các khung tiếp theo dễ trượt khỏi vật hoặc bắt nhầm xe bên cạnh. Ngược lại, `oru_reupdate` quay lui về trạng thái đã lưu `(x_last, P_last)` rồi chạy lại `gap` bước `predict + update` dọc theo đường nội suy tuyến tính $z_i = z_{\text{last}} + \frac{i}{\text{gap}}(z_{\text{new}} - z_{\text{last}})$, giúp **khôi phục ngay vector vận tốc trung bình thực tế của vật qua quãng khuất** và co gọn $P$ hợp lý. Tuy nhiên, ORU vẫn bị giới hạn bởi trần `max_age = 10`: với các xe bị xe buýt dừng che hoàn toàn 7 giây (`gap > 70` bước), track đã bị xoá trước khi có $z_{\text{new}}$, nên ORU không thể cứu các ca `gap_11plus`.

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao:

Hai ví dụ rất rõ ngay trong kết quả máy sinh của bài:

1. **Trong thí nghiệm C (`eval, normal`, trung bình 4 seed) và mở rộng sang D (`oru-on` vs `C-chosen` trên `eval, normal`):**
   - Ở thí nghiệm D (`eval, normal`), cấu hình `C-chosen` và `oru-on` có **`MOTA` gần như đứng yên tuyệt đối** (`0.6724` so với `0.6725`, chỉ chênh `+0.0001`, thậm chí trên `eval, dense` `MOTA` của `oru-on` còn giảm nhẹ từ `0.6475` xuống `0.6458`), kể câu chuyện rằng *"ORU hầu như không làm thay đổi chất lượng tracker"*. Thế nhưng **`IDF1` trên `eval, normal` lại tăng vọt `+0.0333`** (`0.6954 → 0.7287`) và **`HOTA` tăng `+0.0169`** (`0.6114 → 0.6283`, nhờ `AssA` tăng từ `0.5826` lên `0.6118`), kể câu chuyện ngược lại rằng *"chất lượng duy trì danh tính dài hạn tốt hơn hẳn"*!
   - Một cặp đối lập trực diện khác nằm ở **thí nghiệm C (`tuning, normal`)** giữa `n_init 1 · max_age 3` và `n_init 5 · max_age 10`: cấu hình `n_init 1 · max_age 3` có **`MOTA = 0.6282` cao hơn hẳn `+0.0341`** so với `n_init 5 · max_age 10` (`MOTA = 0.5941`), nhưng **`IDF1` lại thấp hơn `-0.0422`** (`0.6702` so với `0.7124`) và **`HOTA` thấp hơn `-0.0077`** (`0.6062` so với `0.6139`, `AssA` chỉ đạt `0.6104` so với `0.6648`, `IDSW` cao gấp 12 lần: `15.25` vs `1.25`).
2. **Vì sao có sự mâu thuẫn này?**
   Công thức $\text{MOTA} = 1 - \frac{\text{FN} + \text{FP} + \text{IDSW}}{\text{GT}}$ phạt mỗi lỗi phát hiện (`FN`, `FP`) và mỗi sự kiện đổi ID tức thời (`IDSW`) với **cùng trọng số bằng 1 khung**. Vì tổng `GT` lên tới `2736–2848` khung/seed, việc `n_init = 1` vớt thêm được `268` khung `TP` (giảm `268` `FN`) dễ dàng áp đảo hoàn toàn hình phạt của `18` `FP` và `14` lần `IDSW` — dù một lần đổi ID ở giữa quãng đường làm hỏng hoàn toàn tính liên tục của quỹ đạo suốt hàng trăm khung sau đó! Ngược lại, **IDF1** tìm phép gán một-một toàn cục trên toàn bộ thời gian sống của quỹ đạo ($\text{IDF1} = \frac{2\,\text{IDTP}}{2\,\text{IDTP} + \text{IDFP} + \text{IDFN}}$): nếu một chiếc xe đi 200 khung bị gãy làm đôi ở khung 100 thành 2 ID khác nhau, MOTA chỉ trừ đúng $1 / \text{GT} \approx 0.00035$, còn IDF1 coi toàn bộ 100 khung của nửa sau là **100 lỗi `IDFN` + 100 lỗi `IDFP`**, và **HOTA** ($\sqrt{\text{DetA} \cdot \text{AssA}}$) phạt nặng vào `AssA` trên cả 19 ngưỡng định vị $\alpha$. Ở `oru-on`, dù `IDSW` cục bộ tăng nhẹ `13.5 → 15.0`, ORU giúp một ID duy nhất bám trọn phần lớn chiều dài quỹ đạo của xe (`IDTP` tăng thêm `+80.5` khung từ `1663.25` lên `1743.75`, `IDFP` giảm sâu từ `293.5` xuống `209.25`), nên IDF1 và HOTA tăng mạnh trong khi MOTA không nhận ra.

## 8. Bonus (không bắt buộc) · ORU (`oru_reupdate`)

- **Kiểm thử đơn vị:** Hàm `oru_reupdate` trong `src/av/av_lab/solution.py` đã vượt qua cả hai bài kiểm thử `test_bonus_oru_follows_virtual_trajectory` và `test_bonus_oru_fixed_values` trong `tests/test_todos.py` (`24 passed`).
- **Kết quả thực nghiệm khi bật `oru=True` trong thí nghiệm D (`configs/oru.json`, nhãn `oru-on`):**
  - **Trên `tuning` (trung bình 4 seed):** `normal` đạt `HOTA 0.6651` (vs `0.6667` khi tắt), `AssA 0.6973` (vs `0.6941`), `IDF1 0.7657` (vs `0.7711`), `IDSW 5.0` (vs `5.0`); `dense` đạt `HOTA 0.5927` (vs `0.5927`), `IDF1 0.6845` (vs `0.6833`), `IDSW 9.75` (vs `9.50`).
  - **Trên `eval` (trung bình 4 seed):** `normal` đạt **`HOTA 0.6283`** (tăng `+0.0169` từ `0.6114`), **`IDF1 0.7287`** (tăng `+0.0333` từ `0.6954`), `AssA 0.6118` (tăng `+0.0292` từ `0.5826`), `RMSE_pos 0.2915 m` (giảm từ `0.2950 m`); `dense` đạt **`HOTA 0.6039`** (tăng `+0.0041` từ `0.5998`), **`IDF1 0.7027`** (tăng `+0.0079` từ `0.6948`), và **`IDSW` giảm từ `33.00` xuống `23.75`** (`-9.25` lần đổi ID/seed).
- **Giải thích vì sao ORU giúp trên các quãng che khuất ngắn nhưng bị giới hạn trên quãng che khuất dài của kịch bản này:**
  Trong `tracker.py`, ORU chỉ được gọi sau khi một track còn sống ghép lại được với phép đo mới tại `gap = time_since_update + 1 >= 2`, và vì cấu hình chọn có `max_age = 10`, ORU chỉ hoạt động trên các quãng mất dấu **`gap` từ 2 đến 11 bước ($0.2\text{–}1.1\text{ s}$)**. Phân phối sự kiện trong `diagnose_tuning_events.csv` cho thấy có rất nhiều pha mất dấu ngắn 2–10 bước trên xe máy đang lượn (`gap_steps` = 2, 3, 4, 6, 9 bước): ở các pha này, phép nội suy ảo $z_i = z_{\text{last}} + \frac{i}{\text{gap}}(z_{\text{new}} - z_{\text{last}})$ uốn lại vector vận tốc $[v_x, v_y]$ sát với hướng lượn thật của xe máy, giúp giảm mạnh lỗi gán dây chuyền về sau (nhờ đó giảm 28% `IDSW` ở `eval, dense` và tăng `+3.33%` `IDF1` ở `eval, normal`). Ngược lại, với sự kiện che khuất đặc trưng của kịch bản là **xe buýt 12 m dừng đón khách 7 s** (tổng thời gian khuất thực tế lên tới **45–204 bước**, tức $4.5\text{–}20.4\text{ s}$, như thấy trong `diagnose_tuning_events.csv` với `gap_steps = 45, 86, 204`), track cũ đã bị xoá từ bước thứ 11 (`time_since_update > max_age`) nên không bao giờ đi tới nhánh `oru_reupdate`. Nếu cố nâng `max_age` lên 80–100 để chờ ORU thì trong suốt 8–10 s mù đó các track trôi tự do sẽ cướp nhầm phép đo của xe khác trước khi xe thật lộ diện.

---

# Nhánh phụ

*(Nhánh phụ hoàn thành đầy đủ: **ROBOT** tại `src/robot/`, dùng cùng MSSV `2A202603499`, seed tuning `[871397, 580387, 512706, 503779]`, seed eval `[935615, 230424, 513890, 497067]`, `pytest`: `27 passed in 1.42s` gồm đủ 8 TODO + Bonus `reid_lookup`).*

## 1. Bộ lọc · thí nghiệm A (Robot)

- **Dự đoán ban đầu** (`src/robot/results.json` → `predictions.A.text`):
  > Tôi đoán trên tuning (normal), HOTA cao nhất ở vùng q cao (1.2 hoặc 2.4) vì khi chưa bật bù chuyển động camera CMC, mỗi lần robot quay cả ảnh trượt ~30 px/khung làm mô hình CV lệch mạnh nên cần Q lớn để giữ hiệp phương sai P và không mất dấu; r khoảng 0.03-0.06 khớp nhiễu box của detector.
- **Kết quả (`normal`, trung bình 4 seed):**

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | `q 0.6 · r 0.06` | 0.3037 | 0.2795 | 2.6565 |
| chọn | `q 1.2 · r 0.015` | 0.3369 | 0.3096 | 12.4770 |

- **Nhận xét nhanh:** Với phép đo box 4 chiều (`dof = 4`), cấu hình chọn `q 1.2 · r 0.015` có `NIS_mean = 12.4770 >> 4` (quá tự tin vào phép đo nhỏ `r = 0.015` để bám nhanh theo cú nhảy box ~30 px/khung khi robot quay lúc chưa có CMC). Hai ô cùng tỉ lệ $q / r = 80$ là `q 1.2 · r 0.015` và `q 2.4 · r 0.03` cho **HOTA tuning gần như bằng hệt nhau (`0.3369` vs `0.3368`, `IDF1 0.3911` vs `0.3910`)** trong khi **`NIS_mean` giảm gần 4 lần (`13.5605` xuống `3.6080`)**! Khác hẳn nhánh AV, ở nhánh Robot cost và gate tầng 1–2 dùng **`1 - IoU` chỉ phụ thuộc kỳ vọng vị trí trạng thái `x` (tức chỉ phụ thuộc tỉ số $Q/R$ qua Kalman gain $K$)** chứ không dùng ma trận $S$ để đóng cổng Mahalanobis, nên nhân đôi cả $q$ và $r$ giữ nguyên quỹ đạo `x` và HOTA nhưng chia 4 đại lượng `NIS`.

## 2. Liên kết · thí nghiệm B (Robot)

- **Dự đoán ban đầu** (`predictions.B.text`):
  > Tôi đoán bậc '+ bù chuyển động camera' và '+ ReID + CMC' sẽ tăng HOTA mạnh nhất trên cả normal và dense, vì khi robot quay với tốc độ 0.5-0.6 rad/s, các box trên ảnh dịch ngang ~30-36 px mỗi khung làm IoU với dự đoán chưa bù sụt mạnh dưới ngưỡng gate min_iou=0.2; ngoại hình ReID giúp giảm đổi ID khi hai người đi cắt nhau.
- **Bảng kết quả (`src/robot/results.json` → `B.eval_means`, trung bình 4 seed eval):**

| bậc | HOTA eval normal | IDF1 (eval normal) | IDSW (eval normal) | HOTA eval dense |
|---|---:|---:|---:|---:|
| `IoU · greedy · 1 tầng` | 0.2980 | 0.3465 | 144.50 | 0.2596 |
| `IoU · Hungarian · 1 tầng` | 0.2970 | 0.3450 | 145.50 | 0.2600 |
| `+ ByteTrack 2 tầng` | 0.3096 | 0.3540 | 148.25 | 0.2676 |
| `+ ngoại hình (ReID)` | 0.3117 | 0.3572 | 138.75 | 0.2736 |
| `+ bù chuyển động camera` | 0.3735 | 0.4119 | 92.25 | 0.3119 |
| `+ ReID + CMC` *(chọn)* | 0.3779 | 0.4165 | 85.75 | 0.3223 |

- **Nhận xét:** Đúng như dự đoán, **`+ bù chuyển động camera` (CMC)** là bước nhảy vọt lớn nhất trên cả `normal` (`HOTA` tăng **`+0.0639`** so với `+ ByteTrack 2 tầng`: `0.3096 → 0.3735`, `MOTA` nhảy `+0.1034` từ `0.5203` lên `0.6237`, `IDSW` giảm từ `148.25` xuống `92.25`) lẫn `dense` (`HOTA` tăng `+0.0443`: `0.2676 → 0.3119`); kết hợp thêm ngoại hình ở **`+ ReID + CMC`** đưa HOTA lên đỉnh `0.3779` (`normal`) và `0.3223` (`dense`), giảm tiếp `IDSW` xuống `85.75` (`normal`) và `139.75` (`dense`).

## 3. Vòng đời · thí nghiệm C & Lỗi còn lại `diagnose` (Robot)

- **Dự đoán C** (`predictions.C.text`):
  > Tôi đoán cấu hình n_init = 3 và max_age = 30 (hoặc 60) sẽ đạt HOTA cao nhất trên tuning (normal), vì n_init = 1 sẽ xác nhận ngay ma-nơ-canh và nhiễu giả làm tăng FP, còn max_age = 5 quá ngắn sẽ xoá track người vừa khuất sau cột trong sảnh gây tăng IDSW khi họ lộ diện lại.
- **Kết quả C (`eval, normal`, trung bình 4 seed):** Runner chọn **`n_init 1 · max_age 30`** (`HOTA tuning 0.4284` vs mặc định `n_init 3 · max_age 30` `0.4109`). Trên `eval, normal`, `n_init 1 · max_age 30` nâng `HOTA` từ `0.3779` lên **`0.3916`** (`+0.0137`) và `MOTA` từ `0.6254` lên `0.6667`, đổi lại `FP` tăng từ `3.25` lên `7.50` và `IDSW` tăng từ `85.75` lên `97.75` (vì ngưỡng mở track `new_thresh = 0.7` đã chặn hầu hết các lần ma-nơ-canh có score trung bình `0.48`, nên `n_init = 1` chịu rất ít FP mà lại lợi lớn về `TP`).
- **Chẩn đoán `diagnose` (tổng 4 seed tuning, `normal`, sau D `reid-180`):** Tổng `282` lần đổi ID gồm `swap_0gap = 23`, **`gap_2_29 = 182` (nhiều nhất, 64.5%)**, `reentry_30plus = 77` (27.3%); đi kèm `while_turning = 162` (57.4%) và `lookalike = 27`. Ví dụ cụ thể trong `src/robot/results/diagnose_tuning_events.csv` (xem trên `view_tuning0_normal.html`, `seed = 871397`): tại `t = 23.9 s – 24.0 s`, người `person = 1` thuộc cặp mặc giống nhau (`lookalike = True`) cắt ngang bị tráo ID liên tiếp `5 → 13 → 5`.

## 4. Thí nghiệm D & Bonus Re-ID dài hạn (`reid_lookup` · Robot)

- **Giả thuyết D** (`predictions.D.text`):
  > Giả thuyết: bật reid_memory = 180 khung (18 s) trên nền C-chosen (đã có appearance=True và cmc=True) sẽ giúp khôi phục ID cũ cho người ra khỏi khung hình khi robot quay rồi quay lại (reentry_30plus), giúp tăng IDF1 và HOTA trên normal/dense, dù có rủi ro nhận nhầm cặp người mặc giống nhau (lookalike).
- **Thay đổi (`src/robot/configs/reid180.json`):** `{"reid_memory": 180}` (nhãn `reid-180`).
- **Kết quả (`src/robot/results.json` → `D.final.means`, trung bình 4 seed):**

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| `C-chosen` (`reid_memory=0`) | 0.4284 | 0.3745 | 0.3916 | 0.3387 | 97.75 |
| `reid-180` (`--final`) | 0.4860 | 0.4358 | 0.4628 | 0.4080 | 71.00 |

- **Kết luận Bonus Robot:** Nhớ đặc trưng ngoại hình EMA trong 18 giây (`reid_memory = 180`) tạo cú nhảy ngoạn mục cho khả năng giữ danh tính dài hạn khi robot quay đầu tuần tra sảnh: trên `eval, normal`, **`HOTA` tăng `+0.0712` (`0.3916 → 0.4628`)**, **`IDF1` tăng vọt `+0.1379` (`0.4172 → 0.5551`)**, `AssA` tăng từ `0.2585` lên `0.3610`, `IDSW` giảm từ `97.75` xuống `71.00` (và số track sinh ra `n_tracks` giảm từ `109.5` xuống `63.25`); trên `eval, dense`, `HOTA` cũng tăng **`+0.0693`** (`0.3387 → 0.4080`) và `IDF1` tăng **`+0.1310`** (`0.3708 → 0.5018`). Dù vậy, trên các cặp mặc đồ giống nhau (`twins` có vector ngoại hình chỉ lệch $0.45 u$), `1 - cos` đôi khi rơi xuống dưới `reid_dist = 0.15` gây ra 27 sự kiện đổi ID `lookalike` trên 4 seed tuning — chứng minh rằng ngoại hình đơn thuần không thể tách hoàn toàn hai người ăn mặc giống hệt nhau nếu thiếu vị trí 3D trong hệ world.

## 5. So sánh hai nhánh AV và Robot: Vì sao thang B tăng ở những bước khác nhau?

Ở thí nghiệm B (trung bình 4 seed `eval, normal`), hai nhánh tăng mạnh HOTA ở **hai bậc hoàn toàn khác nhau** vì **nguyên nhân vật lý làm gãy liên kết ở hai hệ cảm biến khác bản chất**:

1. **Ở nhánh AV (LiDAR trong hệ toạ độ world):** Chuyển động của xe ego đã được khử hoàn toàn khi biến đổi phép đo LiDAR từ hệ xe sang **hệ toạ độ world cố định** (`to_world(ego_pose, LIDAR, z)`), nên việc xe tự hành di chuyển không hề làm trôi toạ độ vật thể. Kẻ thù chính làm đứt liên kết ở AV là **sự suy giảm điểm tin cậy (score rơi xuống $0.1\text{–}0.5$) khi xe máy/ô tô ở xa, đi trong mưa (`rain=0.6`) hoặc bị xe buýt/xe tải che khuất một phần**. Do đó, các bước đổi metric khoảng cách hay thuật toán gán ở 1 tầng gần như đi ngang trên `eval, normal` (`Euclid greedy`: `HOTA 0.5696` → `Mahalanobis greedy`: `0.5671` → `Mahalanobis Hungarian`: `0.5666`), và **bước tăng vọt lớn nhất nằm ở `+ ByteTrack 2 tầng` (`+0.0347` HOTA, lên `0.6013`; ở `eval, dense` tăng từ `0.5424` lên `0.5645`)** nhờ cứu được hàng trăm phép đo điểm thấp để giữ mạch track.
2. **Ở nhánh Robot (Camera 2D gắn trên đầu robot tự hành):** Tracker làm việc trực tiếp trên **mặt phẳng ảnh pixel `[cx, cy, w, h]` chưa khử chuyển động quay của camera**. Khi robot quay đầu ở tốc độ $0.5\text{–}0.6\text{ rad/s}$ ($10\text{ Hz}$, tiêu cự $f_x = 600\text{ px}$), toàn bộ khung ảnh trượt ngang $\Delta u \approx f_x \tan(\Delta\psi) \approx 30\text{–}36\text{ px}$ mỗi khung! Với một người ở trung/xa có bề rộng box chỉ $30\text{–}50\text{ px}$, cú trượt $30\text{ px}$ này làm box thật và box dự đoán CV **trượt lệch hẳn khỏi nhau (`IoU < min_iou = 0.2`)** bất kể detection có điểm cao hay thấp. Vì vậy ở nhánh Robot, `+ ByteTrack 2 tầng` chỉ cải thiện khiêm tốn **`+0.0126` HOTA** (`0.2970 → 0.3096` trên `eval, normal`), còn **cú nhảy quyết định nằm ở `+ bù chuyển động camera` (CMC) với mức tăng `+0.0639` HOTA (`0.3096 → 0.3735`, và lên `0.3779` khi cộng thêm ReID; trên `eval, dense` nhảy từ `0.2676` lên `0.3119` rồi `0.3223`)**, vì phép biến đổi homography `cmc_warp` từ yaw odometry đặt tâm box dự đoán trở lại đúng chỗ người đứng trên ảnh trước khi tính IoU.
