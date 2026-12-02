# Báo cáo Day 18

Mã số: 2A202603087
Link fork GitHub: https://github.com/hungtun/K5-L2-DAY18-PhamHuuHung-2A202603087-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (macOS, Apple M2 GPU `mps`)

## 1. Dữ liệu và rà nhãn

Kết quả đối chiếu nhãn đã rà thủ công bằng lệnh `python scripts/lab.py labels` và kiểm chứng trên hai ảnh tổng hợp `results/test_labels.jpg`, `results/train_labels.jpg`:

- Tập kiểm thử `test_real` (24 ảnh): còn lại **105 `car`**, **24 `person`** · so với nhãn gán sẵn của YOLO26x: **giữ nguyên 116**, **chỉnh 6**, **thêm 7**, **xóa 21**.
- Tập huấn luyện `real_train` (30 ảnh): còn lại **132 `car`**, **7 `person`** · so với nhãn gán sẵn: **giữ nguyên 137**, **chỉnh 2**, **thêm 0**, **xóa 38**.

Qua rà soát từng ảnh, mô hình gán nhãn sơ bộ YOLO26x mắc ba nhóm lỗi chính: (1) gán nhầm người đang đi xe đạp thành `person` (như ở `r018.jpg`, `r025.jpg`, `r029.jpg` trong tập test và `r058.jpg` trong tập train — đã xóa theo quy tắc), (2) gắn box thừa cho các xe quá nhỏ ở tít xa dưới ngưỡng 12×12 pixel hoặc chi tiết nền bị nhầm (nhiều trường hợp phải xóa ở `r045.jpg`, `r047.jpg`, `r054.jpg`, `r061.jpg`), và (3) bỏ sót một số xe/người ở vùng tối hoặc gần mép khung hình (đã bổ sung ở `r012.jpg`, `r016.jpg`, `r026.jpg`, `r027.jpg`).

Một trường hợp khó quyết định là các hàng xe đỗ san sát nhau bị che khuất phần lớn thân xe trong `r028.jpg` và `r015.jpg` (chỉ lộ một mảnh nhỏ đầu xe hoặc kính chắn gió sát nhau): mình chọn giữ và chỉnh khung ôm sát phần nhìn thấy đối với những xe đủ kích thước trên 12×12 pixel, đồng thời bỏ các mảnh quá nhỏ không còn nhận diện rõ hình khối để tránh gây nhiễu cho việc tính IoU. Đáng chú ý, tập `real_train` có sự mất cân bằng lớp rất lớn (132 `car` nhưng chỉ có 7 `person`), báo trước rằng mô hình chỉ học từ ảnh thật sẽ rất yếu ở lớp `person`.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 66.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.0 | 65.3 | 16.7 | 79.2 |
| synth_only | 33.4 | 49.2 | 17.6 | 99.8 |

Kết quả hai baseline cho thấy hai vấn đề rõ rệt. Thứ nhất, `real_only` chỉ đạt AP50 thật **41.0** vì tập `real_train` chỉ có 7 mẫu `person`, kéo `AP50 person` xuống rất thấp (**16.7**) trong khi `car` đạt **65.3**. Thứ hai, `synth_only` đạt gần tuyệt đối trên miền mô phỏng (**99.8**) nhưng tụt mạnh xuống **33.4** trên ảnh thật (Recall chỉ **31.0%**), tạo ra **domain gap lên tới 66.4 điểm AP50**.

Khi mở `results/synth_only_misses.jpg`, tình trạng bỏ sót nghiêm trọng nhất xảy ra trên các ảnh phố thật nhiều vật thể nhỏ và che khuất: ở `r011.jpg`, mô hình thậm chí bỏ sót cả chiếc xe tải trắng Penske lớn đi ngay phía trước cùng các xe nhỏ và người đi bộ bên lề; ở `r015.jpg`, hai xe trắng đỗ sát mép phải bị cắt khung một phần và nhóm người đi bộ phía vỉa hè trái đều bị bỏ sót (khung đỏ); ở `r028.jpg` và `r020.jpg`, hầu hết xe nhỏ ở xa và người qua đường dưới ánh nắng gắt/bóng cây đều không được phát hiện.

Đối chiếu với `results/synth_only_batch.jpg` và thống kê từ `data/synth.csv`, sự khác biệt giữa ảnh mô phỏng CARLA và ảnh thật rất lớn: (1) toàn bộ ảnh thật đều là ban ngày trời khô có bóng đổ gắt và độ tương phản cao, trong khi 448 ảnh CARLA có tới **224 ảnh ban đêm**, **224 ảnh mưa** và **112 ảnh sương mù** (như `train-s-01-0004.jpg`, `train-s-02-0055.jpg`); (2) ảnh CARLA thường chỉ có 1–2 vật thể kích thước lớn đứng tách biệt trên mặt đường phẳng sạch, đặc biệt có **217/448 ảnh có `n_car = 0`** chứa chiếc xe minibus trắng lớn không được gán nhãn (như `m025.jpg`, `train-s-01-0018.jpg`), khiến mô hình học nhầm rằng xe trắng kích thước lớn là nền (lý giải việc bỏ sót xe tải trắng ở `r011.jpg`).

## 3. Quá trình thử nghiệm

Các thử nghiệm được thiết kế lần lượt theo nguyên tắc thay đổi từng yếu tố một, theo dõi cả số liệu trên `test_real` lẫn ảnh soát `*_batch.jpg`, `*_augmented.jpg` và `*_misses.jpg`:

1. **`thu1` (Trộn `real: 1` + `200` ảnh synthetic, không augmentation):**
   - *Giả thuyết:* Thêm 200 ảnh CARLA vào 30 ảnh thật sẽ bổ sung nhiều mẫu `person` và tăng AP50 thật so với `real_only` (41.0).
   - *Kết quả:* AP50 thật chỉ đạt **41.2** (`car`: 68.5, `person`: 14.0), gần như đi ngang so với `real_only`. Soát `results/thu1_batch.jpg` cho thấy cả 8 ảnh trong batch đầu đều là ảnh CARLA (nhiều cảnh đêm, mưa và minibus trắng), tức 30 ảnh thật (chiếm 13%) bị lấn át hoàn toàn.
   - *Quyết định:* Giảm lượng synthetic và lặp lại ảnh thật để cân bằng hai miền dữ liệu.

2. **`thu2` (Cân bằng tỉ lệ: `real: 3` + `100` ảnh synthetic, không augmentation):**
   - *Giả thuyết:* Giảm `synth.count` từ 200 xuống 100 và nhân ảnh thật lên 3 lần (`90 thật : 100 synth`) sẽ giúp mô hình giữ đặc trưng đường thật trong khi vẫn học thêm `person` từ CARLA.
   - *Kết quả:* AP50 thật tăng lên **44.0** (+3.0 so với `real_only`), đặc biệt `person` nhảy từ 14.0 lên **21.9**. Trên `results/thu2_batch.jpg`, ảnh thật (`r061.jpg`, `r057.jpg`, `r052.jpg`, `r060.jpg`) đã xuất hiện cân đối 4/8 ảnh trong batch, nhưng 4 ảnh CARLA đi kèm (`m060.jpg`, `mix-s-01-0015.jpg`, `m076.jpg`, `train-s-02-0029.jpg`) vẫn là cảnh đêm/mưa có minibus không gán nhãn.
   - *Quyết định:* Thử lọc bỏ cảnh đêm, mưa, sương mù và cảnh không có ô tô.

3. **`thu3` (Lọc synthetic: `real: 3` + `60` ảnh synthetic với `night: 0, rain: 0, fog: 0, min_car: 1`):**
   - *Giả thuyết:* Trong `data/synth.csv` chỉ có đúng 60 ảnh vừa ban ngày, không mưa, không sương mù vừa có ít nhất 1 `car`; lọc sạch như vậy sẽ loại bỏ minibus không nhãn và cảnh tối.
   - *Kết quả:* `results/thu3_batch.jpg` cho thấy ảnh CARLA (`m068.jpg`, `train-s-03-0021.jpg`, `train-s-03-0060.jpg`) sạch và gần ánh sáng đường thật hơn hẳn, giúp Recall tăng từ 50.4 lên **55.0** và Precision tăng từ 73.0 lên **74.7**. Tuy nhiên, AP50 thật lại giảm nhẹ về **42.6** (`person`: 19.5) vì thu hẹp xuống còn 60 ảnh synthetic làm giảm độ đa dạng mẫu người.
   - *Quyết định:* Giữ mốc dữ liệu `90 thật + 100 synth` của `thu2` làm nền để kiểm thử riêng tác động của augmentation đơn giản, rồi sau đó mở rộng điều kiện lọc nhẹ hơn (`night: 0, fog: 0, min_car: 1` có 116 ảnh để vẫn đủ 100 ảnh).

4. **`thu4` (Chỉ dùng augmentation đơn giản online trên cấu hình `thu2`):**
   - *Giả thuyết:* Bật các phép biến đổi đơn giản gồm `fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`, `translate: 0.1`, `scale: 0.5` sẽ giúp mô hình thích nghi ánh sáng/màu sắc và đặc biệt là học phát hiện vật thể ở kích thước nhỏ hơn (nhờ `scale: 0.5`).
   - *Kết quả:* AP50 thật tăng vọt lên **49.8** (+5.8 so với `thu2`, +8.8 so với `real_only`), trong đó `car` tăng mạnh lên **74.1** và `person` lên **25.4**. Kiểm tra `results/thu4_batch.jpg` xác nhận sau khi lật, đổi HSV và thu nhỏ ảnh (`r061.jpg`, `r052.jpg`, `r060.jpg`), vật thể vẫn rõ nét và khung box bám rất sát. Trên `results/thu4_misses.jpg`, xe tải Penske ở `r011.jpg` và cặp xe trắng ở `r015.jpg` đã được tìm thấy, nhưng người đi bộ nhỏ ở xa (`r028.jpg`, `r032.jpg`, `r015.jpg`) vẫn bị sót nhiều.
   - *Quyết định:* Giữ bộ augmentation đơn giản này và thử augmentation nâng cao online (`mosaic`).

5. **`thu5` (Augmentation nâng cao online: thêm `mosaic: 1.0` vào `thu4`):**
   - *Giả thuyết:* Ghép 4 ảnh làm 1 bằng `mosaic: 1.0` sẽ tạo thêm nhiều vật nhỏ và hòa trộn bối cảnh thật–giả trong cùng khung hình.
   - *Kết quả:* `person` tăng nhẹ lên **26.5** và Precision nhảy lên **84.6**, nhưng `car` giảm xuống 68.7 khiến AP50 thật còn **47.6**. Quan sát `results/thu5_batch.jpg` và log huấn luyện cho thấy mosaic ghép đột ngột cảnh đêm CARLA cạnh ảnh thật ban ngày (`r052.jpg`, `r061.jpg`) và làm bài toán khó hơn nên ở mức 400 bước (17 epoch), `box_loss` cuối vẫn còn cao (~1.20), mô hình chưa hội tụ đủ.
   - *Quyết định:* Tạm tắt `mosaic` để thử phương pháp tăng cường sát bài toán hơn: dán vật thể cắt sẵn trực tiếp lên nền ảnh thật (offline copy-paste) nhằm bổ sung mạnh mẫu `person` cỡ nhỏ trên bối cảnh đường thật.

6. **`thu6` (Augmentation nâng cao offline dán vật thể: `copies: 2`, `apply_to: "real"`, `paste_person: 4`, `paste_car: 3`, `brightness: 0.15`, `contrast: 0.15`, `blur: 0.5`, tăng `iterations: 800`):**
   - *Giả thuyết:* Dán thêm người và xe ở kích thước nhỏ–vừa theo phối cảnh chân trời trực tiếp lên 30 ảnh đường thật (tạo thêm 60 ảnh augmented) kết hợp tăng lên 800 bước (25 epoch) sẽ phá vỡ nút thắt thiếu mẫu `person` trên nền thật.
   - *Kết quả:* Bước nhảy lớn nhất — AP50 thật đạt **53.0** (+12.0 so với `real_only`), **`person` tăng mạnh lên 32.0** (gần gấp đôi baseline) và Recall đạt **60.5**. Soát `results/thu6_augmented.jpg` thấy các vật thể dán (như nhóm 3 người đi bộ trên vạch qua đường ở hàng dưới, xe con dọc chân trời ở hàng giữa) có tỉ lệ kích thước hợp lý, rìa được làm mờ nhẹ nên hòa vào nền thật khá tự nhiên. Trên `results/thu6_misses.jpg`, mô hình bắt đầu nhận ra người băng qua đường ở `r024.jpg`, `r028.jpg` và người trên vỉa hè xa ở `r011.jpg`.
   - *Quyết định:* Kết hợp cơ chế copy-paste hiệu quả này với việc lọc sạch 100 ảnh synthetic ban ngày có ô tô (`night: 0, fog: 0, min_car: 1`), nâng độ phân giải `imgsz: 640` để bắt vật nhỏ tốt hơn, mở khóa toàn bộ mạng (`freeze: 0`) và tăng `iterations: 1000`.

7. **`thu7` (Kết hợp tối ưu: lọc `100` ảnh synth `night: 0, fog: 0, min_car: 1` + offline copy-paste trên nền thật + simple online aug + `imgsz: 640`, `freeze: 0`, `iterations: 1000`):**
   - *Giả thuyết:* Khi kết hợp nền ảnh synth ban ngày sạch (đủ 100 ảnh có cả `car` và `person`, không có minibus thiếu nhãn và cảnh tối), tăng số mẫu `person` trên nền thật qua offline copy-paste, nâng độ phân giải lên 640 để giữ chi tiết vật nhỏ và mở khóa backbone (`freeze: 0`) với 1000 bước, AP50 trên cả hai lớp — đặc biệt là `person` — sẽ bứt phá mạnh.
   - *Kết quả:* AP50 thật đạt **64.8** (+23.8 so với `real_only`), trong đó **`person` bứt phá từ 16.7 lên 59.3** (+42.6 điểm), `car` đạt **70.3**, Precision tăng lên **85.4** và AP50 synth vẫn giữ **98.8**. Soát `results/thu7_batch.jpg` (`r061_c1.jpg`, `r063_c1.jpg`, `train-s-03-0041.jpg`, `val-s-04-0002.jpg`) và `results/thu7_augmented.jpg` cho thấy ảnh synthetic đều là ban ngày có đủ hai lớp, box dán vật thể chính xác (đôi lúc vật dán nhỏ hơi gần mũi xe đỗ sẵn như ở `r061_c1.jpg` nhưng vẫn nằm trong ngưỡng che khuất cho phép dưới 30%). Trên `results/thu7_misses.jpg`, các ảnh người đi bộ gần như `r024.jpg` hay `r011.jpg` đã biến mất khỏi nhóm 6 ảnh sót nhiều nhất; chỉ còn sót các vật thể cực nhỏ hoặc bị che sâu trong bóng râm (`r028.jpg`, `r032.jpg`, `r020.jpg`).

## 4. Kết quả và kết luận

Bảng tổng hợp từ `python scripts/lab.py compare`:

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

- **Cấu hình đã chọn:** **`thu7`** (`experiments/thu7.json`).
- **Mức cải thiện so với `real_only`:** AP50 thật tăng **+23.8 điểm** (từ **41.0** lên **64.8**); trong đó lớp `person` tăng mạnh nhất **+42.6 điểm** (16.7 → 59.3), lớp `car` tăng **+5.0 điểm** (65.3 → 70.3) và Precision tăng **+10.1 điểm** (75.3 → 85.4). Bốn yếu tố quyết định hiệu quả là: (1) cân bằng tỉ lệ ảnh thật/synth (`real: 3` với `100` synth), (2) lọc ảnh synth ban ngày có ô tô để loại nhiễu minibus và cảnh đêm, (3) kết hợp augmentation đơn giản (`fliplr`, `hsv`, `scale`) với dán vật thể offline lên nền thật (`paste_person`, `paste_car`), và (4) tăng `imgsz: 640`, mở khóa backbone (`freeze: 0`) cùng đủ số bước train (`1000`).

**Giới hạn của bằng chứng:** Toàn bộ quá trình so sánh và chọn cấu hình được thực hiện lặp đi lặp lại trên cùng một tập `test_real` chỉ gồm **24 ảnh thật** (với vỏn vẹn **24 box `person`** và **105 box `car`**) và chạy với một hạt giống cố định (`seed = 0`). Với cỡ mẫu nhỏ như vậy, chỉ cần thêm hoặc bớt vài dự đoán đúng ở lớp `person` là AP50 có thể dao động mạnh vài điểm; ngoài ra, việc chọn mô hình tốt nhất sau 9 lượt thử nghiệm trên cùng một tập đánh giá có nguy cơ gây **lạc quan quá mức (overfitting vào tập chọn cấu hình)** nên mức tăng trên tập chấm ẩn độc lập có thể khác biệt đôi chút so với con số +23.8 điểm trên `test_real`.
