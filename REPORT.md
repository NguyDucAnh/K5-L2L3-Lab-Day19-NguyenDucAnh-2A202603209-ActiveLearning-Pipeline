# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`.
- **Cấu hình train:** 50 epoch, ảnh 640 px, `freeze=23`; dùng RTX 3050 với PyTorch `2.11.0+cu128` và Ultralytics `8.4.215`. Các vòng dùng cùng cấu hình và cùng bộ test đã chốt.
- **Bộ test:** 30 ảnh, 99 box: `car` 80, `truck` 8, `pedestrian` 11. Có 10 ảnh từ mỗi recording R04, R05 và R06.
- **Chọn vòng 0:** dùng danh sách do `python tools/al.py init --seed 42` tạo. Danh sách gồm 20 ảnh trải trên 7 recording của pool (2–3 ảnh mỗi recording), có lọc ảnh quá gần nhau trong cùng recording. Mục đích là có nhiều cảnh/đoạn ghi hơn thay vì lấy dồn một đoạn.
- **Quy ước tự thêm:** không ghi nhận quy ước bổ sung; áp dụng [guideline gán nhãn](docs/GUIDELINE.md), gồm ngưỡng cao 16 px và chỉ gán phần vật nhìn thấy.

## 2. Kết quả từng phase

Bảng dưới đây lấy từ `results/summary.md`. Các vòng dùng cùng test; `AP50` là AP tại IoU 0,50. Precision, Recall và F1 được tính ở ngưỡng confidence 0,25.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.499 | 0.735 | 0.727 | 0.731 | 0.811 | 0.150 | 0.535 |
| round0 | 20 | 0.491 | 0.787 | 0.707 | 0.745 | 0.860 | 0.145 | 0.467 |
| round1 | 35 | 0.547 | 0.771 | 0.818 | 0.794 | 0.915 | 0.229 | 0.496 |
| round2 | 50 | 0.570 | 0.772 | 0.788 | 0.780 | 0.909 | 0.302 | 0.500 |

## 3. Từng vòng active learning

Vòng 0 có 20/20 ảnh đã duyệt với 44 box. Hai vòng active learning đều duyệt hết danh sách model chọn.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | Ảnh bất định tiêu biểu |
|---|---:|---|---|
| round1 | 15/15 | 64 / 0 / 0 / 10 / 5 | `d19_089.jpg`, uncertainty 0.9458 (7 box ở ngưỡng chấm điểm); model còn thiếu chắc chắn về dự đoán của ảnh này. |
| round2 | 15/15 | 48 / 2 / 0 / 2 / 0 | `d19_188.jpg`, uncertainty 0.7819 (5 box ở ngưỡng chấm điểm); điểm bất định cao khiến ảnh được ưu tiên chọn. |

## 4. Phân tích

- **So với baseline:** mAP50 tăng từ 0.499 lên 0.570 sau round2 (+0.071). AP50 `car` tăng 0.811 → 0.909 (+0.098); `truck` tăng 0.150 → 0.302 (+0.152); `pedestrian` giảm 0.535 → 0.500 (-0.035). Round0 chưa cải thiện mAP (0.491), nhưng round1 và round2 tăng dần.
- **Lớp cải thiện nhiều nhất:** `truck`, tăng 0.152 AP50 so với baseline. **Lớp yếu nhất so với baseline:** `pedestrian`, giảm 0.035. Bộ test chỉ có 8 truck và 11 pedestrian so với 80 car, nên các AP của hai lớp ít mẫu có thể dao động đáng kể. Người nhỏ hoặc bị che và sự khác nhau về hình dạng phương tiện cũng có thể làm dự đoán khó hơn; đây là giả thuyết, không phải kết luận nhân quả từ phép đo này.
- **Ví dụ bỏ sót:** ở `d19_037.jpg`, nhãn test có một pickup lớp `car` tại khoảng (156, 125)–(404, 212), nhưng dự đoán round2 không có box khớp với pickup đó. Ảnh có thêm một xe nhỏ hơn được dự đoán. Một khả năng là hình dáng pickup nhìn ngang khó khớp với đặc trưng `car` mà model học được từ tập train nhỏ.
- **Ví dụ nhận nhầm:** ở `d19_084.jpg`, round2 dự đoán một box `pedestrian` confidence 0.69 tại khoảng (246, 70)–(380, 191), phủ lên thân xe buýt. Xe buýt không thuộc các lớp cần gán; có thể các mảng cửa sổ/thân xe đã khiến model nhầm với người. `metrics.json` ghi round2 có FN/FP lần lượt: `car` 10/14, `truck` 6/3, `pedestrian` 5/6.
- **Ảnh được chọn:** round0 dùng danh sách seed 42, phân bố trên nhiều recording. Round1 và round2 dùng điểm bất định từ model, rồi lọc ảnh quá gần về thời gian hoặc gần trùng hình. Ví dụ, điểm của `d19_089.jpg` được chọn cho round1 là 0.9458; `d19_188.jpg` được chọn cho round2 là 0.7819. Điểm này biểu thị độ không chắc chắn theo confidence, không tự nó xác nhận ảnh có lỗi nhãn.

## 5. Giới hạn

- Bộ test nhỏ, chỉ 30 ảnh từ ba recording (10 ảnh mỗi recording); các frame trong cùng recording có thể tương tự nhau. Do đó kết quả không đại diện cho mọi cảnh giao thông. Số mẫu `truck` và `pedestrian` cũng thấp, nên AP theo lớp nhạy với từng dự đoán.
- Tôi dừng sau round2 vì đây là vòng cuối bắt buộc; round3 là tùy chọn. Round2 đã tạo danh sách và pre-label cho round3, nhưng tôi chưa gán nhãn hoặc train vòng đó. Nếu có thêm hai giờ, tôi sẽ soát danh sách round3, sửa pre-label theo cùng guideline, train với cấu hình giữ nguyên và ghi kết quả; không dùng test để chọn cấu hình.
