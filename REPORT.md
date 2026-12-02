# Báo cáo Day 18

Mã số: 2A202603087
Link fork GitHub: https://github.com/hungtun/K5-L2-DAY18-PhamHuuHung-2A202603087-DomainGapAugmentation
Nơi train và thiết bị: Máy cá nhân macOS Apple M2, GPU `mps`

## 1. Dữ liệu và rà nhãn

Kết quả lệnh `python scripts/lab.py labels` và soát trên `results/test_labels.jpg`, `results/train_labels.jpg`:
- `test_real`: 105 `car`, 24 `person`; giữ nguyên 116, chỉnh 6, thêm 7, xóa 21.
- `real_train`: 132 `car`, 7 `person`; giữ nguyên 137, chỉnh 2, thêm 0, xóa 38.

Lỗi hay gặp của nhãn gán sẵn là nhận nhầm người đi xe đạp thành `person` ở `r018.jpg`, `r025.jpg`, `r058.jpg`, gắn box thừa cho xe quá nhỏ dưới 12×12 pixel ở `r045.jpg`, `r054.jpg`, và bỏ sót xe/người ở vùng tối như `r012.jpg`, `r026.jpg`. Trường hợp khó quyết định là dãy xe đỗ chồng lấp ở `r028.jpg` và `r015.jpg`; mình chỉ giữ các xe lộ đủ hình khối trên 12×12 pixel và vẽ box ôm sát phần nhìn thấy.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 66.4

| Baseline | AP50 thật | AP50 car thật | AP50 person thật | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.0 | 65.3 | 16.7 | 79.2 |
| synth_only | 33.4 | 49.2 | 17.6 | 99.8 |

`real_only` đạt 41.0 do tập train chỉ có 7 mẫu `person`, kéo `AP50 person` xuống 16.7. `synth_only` đạt 99.8 trên miền mô phỏng nhưng tụt xuống 33.4 trên ảnh thật, tạo domain gap 66.4 điểm AP50. Trên `results/synth_only_misses.jpg`, mô hình bỏ sót xe tải trắng lớn cùng người đi bộ ở `r011.jpg` và hai xe đỗ sát mép phải ở `r015.jpg`. Khác biệt chính nằm ở bối cảnh: ảnh thật toàn ban ngày nắng gắt, nhiều xe nhỏ chen chúc; còn 448 ảnh CARLA trong `results/synth_only_batch.jpg` có 224 ảnh đêm, 224 ảnh mưa, 112 ảnh sương mù và 217 ảnh có xe minibus trắng lớn không gán nhãn như `m025.jpg`, `train-s-01-0018.jpg`.

## 3. Quá trình thử nghiệm

- `thu1` — Giả thuyết: thêm 200 ảnh synth vào 30 ảnh thật sẽ bổ sung `person` và tăng AP50. Kết quả: AP50 thật đạt 41.2, `person` tụt về 14.0. Soát `results/thu1_batch.jpg` thấy cả 8 ảnh đầu đều là CARLA nên ảnh thật bị loãng. Quyết định: giảm synth và lặp ảnh thật.
- `thu2` — Giả thuyết: đặt `real: 3` và giảm `synth.count` còn 100 để cân bằng tỉ lệ 90 thật và 100 synth. Kết quả: AP50 thật tăng lên 44.0, `person` lên 21.9. Soát `results/thu2_batch.jpg` thấy ảnh thật đã cân đối nhưng ảnh CARLA đi kèm vẫn nhiều cảnh đêm/mưa có minibus như `m060.jpg`, `m076.jpg`. Quyết định: lọc ảnh synth sạch hơn.
- `thu3` — Giả thuyết: lọc 60 ảnh synth ban ngày, không mưa, không sương mù và `min_car: 1` để loại nhiễu minibus và cảnh tối. Kết quả: `results/thu3_batch.jpg` sạch hơn hẳn, Recall tăng lên 55.0 nhưng AP50 thật giảm nhẹ về 42.6 do ít mẫu `person` hơn. Quyết định: giữ mốc 90 thật + 100 synth để đo riêng augmentation đơn giản.
- `thu4` — Giả thuyết: chỉ bật augmentation đơn giản gồm `fliplr`, `hsv`, `translate`, `scale: 0.5` để cải thiện ánh sáng và vật nhỏ. Kết quả: AP50 thật nhảy lên 49.8, `car` đạt 74.1 và `person` đạt 25.4. Trên `results/thu4_batch.jpg`, ảnh sau biến đổi vẫn rõ nét và box bám sát vật thể; `results/thu4_misses.jpg` cho thấy lỗi còn lại chủ yếu là `person` nhỏ ở xa. Quyết định: thử thêm augmentation nâng cao `mosaic`.
- `thu5` — Giả thuyết: bật thêm `mosaic: 1.0` từ `thu4` để tăng mật độ vật nhỏ và trộn khung thật với synth. Kết quả: `person` lên 26.5 và Precision đạt 84.6, nhưng AP50 thật giảm về 47.6 do 400 bước chưa đủ hội tụ và `results/thu5_batch.jpg` ghép ảnh đêm CARLA cạnh ảnh thật ban ngày. Quyết định: tắt `mosaic`, chuyển sang dán vật thể offline lên nền thật.
- `thu6` — Giả thuyết: bật offline copy-paste với `copies: 2`, `apply_to: "real"`, `paste_person: 4`, `paste_car: 3`, kết hợp đổi sáng/tương phản nhẹ, `blur: 0.5` và tăng lên 800 bước để bù thiếu `person` cỡ nhỏ trên nền thật. Kết quả: AP50 thật tăng vọt lên 53.0, `person` lên 32.0 và Recall đạt 60.5. Soát `results/thu6_augmented.jpg` thấy người và xe dán đúng phối cảnh mặt đường, không vỡ hình; `results/thu6_misses.jpg` đã bắt được người đi bộ ở `r024.jpg` và `r011.jpg`. Quyết định: giữ copy-paste, kết hợp lọc 100 ảnh synth ban ngày và tăng độ phân giải.
- `thu7` — Giả thuyết: kết hợp `thu6` với lọc 100 ảnh synth ban ngày không sương mù có ô tô `night: 0, fog: 0, min_car: 1`, tăng `imgsz: 640`, mở khóa `freeze: 0` và train 1000 bước. Kết quả: AP50 thật đạt 64.8, `person` nhảy lên 59.3, `car` đạt 70.3 và Precision đạt 85.4. Soát `results/thu7_batch.jpg` và `results/thu7_augmented.jpg` xác nhận ảnh synth đều ban ngày có đủ hai lớp, box dán sát vật thể như ở `r061_c1.jpg`, `r063_c1.jpg`; `results/thu7_misses.jpg` giảm mạnh lỗi bỏ sót người đi bộ.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 41.0 | 65.3 | 16.7 | 56.6 | 75.3 | 79.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.4 | 49.2 | 17.6 | 31.0 | 88.9 | 99.8 |
| thu7 | 90+100+60 | 1000 | 640 | 0 | 64.8 | 70.3 | 59.3 | 58.9 | 85.4 | 98.8 |
| thu6 | 90+100+60 | 800 | 480 | 10 | 53.0 | 73.9 | 32.0 | 60.5 | 75.7 | 99.8 |
| thu4 | 90+100+0 | 400 | 480 | 10 | 49.8 | 74.1 | 25.4 | 53.5 | 75.0 | 100.0 |
| thu5 | 90+100+0 | 400 | 480 | 10 | 47.6 | 68.7 | 26.5 | 51.2 | 84.6 | 100.0 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 44.0 | 66.1 | 21.9 | 50.4 | 73.0 | 98.0 |
| thu3 | 90+60+0 | 400 | 480 | 10 | 42.6 | 65.7 | 19.5 | 55.0 | 74.7 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 41.2 | 68.5 | 14.0 | 52.7 | 74.7 | 99.8 |

Cấu hình được chọn là `thu7`, cải thiện **+23.8 điểm AP50** so với `real_only`, đưa AP50 thật từ 41.0 lên 64.8, riêng `person` tăng +42.6 điểm và `car` tăng +5.0 điểm. Hiệu quả đến từ việc cân bằng ảnh thật và synth ban ngày có ô tô, kết hợp augmentation đơn giản với dán vật thể offline lên nền thật, đồng thời nâng `imgsz: 640` và mở khóa `freeze: 0`.

Giới hạn của bằng chứng là toàn bộ 9 lượt đều so sánh trên cùng 24 ảnh `test_real` với chỉ 24 box `person` và chạy bằng một seed duy nhất `seed = 0`. Việc chọn cấu hình lặp lại trên tập đánh giá quá nhỏ dễ gây overfit vào tập so sánh và chênh lệch vài dự đoán có thể làm AP50 dao động đáng kể, nên mức tăng trên tập chấm độc lập có thể khác so với +23.8 điểm.
