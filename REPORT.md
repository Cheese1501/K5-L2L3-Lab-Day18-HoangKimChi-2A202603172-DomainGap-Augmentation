# Báo cáo Day 18

Mã số: 2A202603172
Link fork GitHub: https://github.com/Cheese1501/K5-L2L3-Lab-Day18-HoangKimChi-2A202603172-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Các kết quả nộp chạy trên Google Colab, Tesla T4; Python 3.13.16, PyTorch 2.14.1+cu130. Rà nhãn và kiểm bài trên Windows, Python 3.12.10, CPU.

## 1. Dữ liệu và rà nhãn

Tôi tự xem và sửa nhãn của 24 ảnh test_real và 30 ảnh real_train bằng công cụ offline. AI hỗ trợ lập checklist nghi vấn và đối chiếu XML; quyết định nhãn do tôi thực hiện. Nhãn simulator được giữ nguyên. Tập test_real chỉ dùng để đánh giá và chọn cấu hình, không dùng cho huấn luyện, tham chiếu màu hay cắt vật thể.

Kết quả nguyên văn từ lệnh `python scripts/lab.py labels` sau lần cập nhật cuối:

```text
test: 102 car, 36 person · so với gán sẵn: giữ nguyên 130, chỉnh 2, thêm 6, xóa 11
train: 136 car, 12 person · so với gán sẵn: giữ nguyên 145, chỉnh 0, thêm 3, xóa 32
```

Một lỗi cụ thể là nhãn car bao nắp capo xe gắn camera ở đáy ảnh: tôi bỏ box đó trong r019.jpg, r030.jpg và r045.jpg. Các thay đổi khác gồm bổ sung vật thể thiếu và chỉnh box; số lượng ở trên là kết quả so khớp của công cụ, không phải tổng số thao tác chuột.

Ca khó là r077.jpg: xe phía trước che gần hết xe phía sau nên tôi quyết định bỏ box xe phía sau. Với r011.jpg, tôi xác định đó là xe tải và giữ lớp car theo quy tắc của bài. Với r015.jpg, tôi xác định các xe thuộc car và giữ nguyên. Gợi ý ban đầu của trợ lý về xe buýt ở hai ảnh này không được dùng làm kết luận nhãn.

## 2. Baseline và domain gap

Hai baseline và các thử nghiệm trong bảng đều dùng cùng bộ nhãn đã chốt, quy trình train phiên bản 2, cùng cấu hình cơ sở 400 bước mục tiêu, imgsz 480 và freeze 10. Seed mặc định là 0. Lượt real_only chỉ có 30 ảnh thật, lượt synth_only có 448 ảnh mô phỏng. AP50 được tính bởi bộ đo của lab từ dự đoán đã lưu trên hai tập test, không lấy số validation nội bộ của Ultralytics.

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 50.6 | 64.6 | 36.7 | 71.2 |
| synth_only | 32.5 | 38.8 | 26.3 | 95.5 |

Domain gap (điểm AP50): 63.0

Phép tính là 95.5 − 32.5 = 63.0 điểm AP50 ở chính hàng synth_only. Lượt chỉ train synth đạt cao trên ảnh mô phỏng nhưng thấp trên ảnh thật, thấp hơn real_only 18.1 điểm. Đây là bằng chứng về domain gap trong thí nghiệm này; không đồng nhất chênh lệch hai baseline với định nghĩa domain gap trên.

Trong `results/synth_only_misses.jpg`, r011.jpg có người nhỏ đứng sát gốc cây bên phải trong bóng tối được vẽ đỏ, tức bị bỏ sót ở ngưỡng tin cậy dùng để minh họa. Nhiều xe nhỏ ở xa cũng đỏ trong khi xe gần giữa đường được tìm thấy. `results/real_only_misses.jpg` vẫn bỏ sót người này và nhiều người/xe nhỏ trong r028.jpg. Vì vậy dữ liệu thật ít chưa giải quyết hết vật nhỏ và che khuất. Hình misses dùng ngưỡng tin cậy 0.25, còn AP50 sử dụng đường precision–recall từ toàn bộ dự đoán đã xuất; không suy AP từ số khung đỏ trên một ảnh.

So `results/synth_only_batch.jpg` với `results/real_only_batch.jpg`, ảnh mô phỏng thường có người lớn, rõ, đường vắng, xe buýt lớn làm nền, vật liệu và ánh sáng render; ảnh train thật có bóng cây gắt, xe đỗ chồng nhau và người nhỏ sát lề. Bộ synth còn nhiều cảnh đêm, mưa/sương khác cảnh đường thật ban ngày. Khác biệt về texture, ánh sáng, tỉ lệ và mật độ vật là các nguyên nhân hợp lý của bỏ sót; đây là diễn giải từ ảnh, chưa phải kết luận nhân quả đã tách riêng từng yếu tố. Các ảnh train thật được dùng để đối chiếu hình ảnh và làm nguồn màu cho FDA; test_real không được dùng làm tham chiếu train.

Một baseline CPU đã chạy trước khi chuyển cloud: 823 giây, AP50 thật 53.6; nhân thời gian đó cho khoảng 10 lượt được 137.2 phút, vượt 2 giờ. Sau đó toàn bộ bảng nộp được chạy lại trên T4 trong phiên cloud; tổng trường train_seconds của 10 lượt là 805 giây, chưa gồm cài đặt, tải model, dự đoán và xem ảnh. Bản CPU được sao lưu trong work, không trộn vào bảng GPU. Chênh baseline CPU/GPU cho thấy seed cố định không đảm bảo trùng kết quả giữa môi trường; không quy toàn bộ chênh lệch cho riêng thiết bị vì phiên bản phần mềm cũng khác.

## 3. Quá trình thử nghiệm

Các lượt chạy trong notebook đi từ trộn dữ liệu tới lọc, augmentation đơn giản và nâng cao. Nhật ký cloud ghi cấu hình gốc của từng lượt; hàm trong notebook chọn lượt có AP50 thật cao nhất trong nhóm ứng viên đã chạy. Các ảnh batch, augmented và misses dưới đây được trợ lý soát lại sau khi nhận ZIP; không coi việc soát sau này là bằng chứng đã kiểm bằng mắt trước mọi lượt train. Tôi không sửa `scripts/augment.py` hay mã train/check của lab. Mỗi thử nghiệm có note giả thuyết, và giữ seed 0 ngoại trừ chot_s1.

| Lượt | Đối chiếu | Thật + synth + offline | AP50 thật | car | person | Δ với đối chiếu | Δ với real_only |
|---|---|---|---:|---:|---:|---:|---:|
| thu1 | real_only | 30 + 200 + 0 | 61.0 | 70.5 | 51.5 | +10.4 | +10.4 |
| thu2 | thu1 | 30 + 100 + 0 | 55.1 | 65.8 | 44.4 | -5.9 | +4.5 |
| thu3 | thu1 | 90 + 200 + 0 | 55.2 | 64.1 | 46.4 | -5.8 | +4.6 |
| loc1 | thu1 | 30 + 200 + 0 | 63.6 | 71.4 | 55.8 | +2.6 | +13.0 |
| aug_don | loc1 | 30 + 200 + 0 | 62.8 | 71.4 | 54.2 | -0.8 | +12.2 |
| aug_mosaic | aug_don | 30 + 200 + 0 | 64.5 | 70.8 | 58.3 | +1.7 | +13.9 |
| aug_style | aug_mosaic | 30 + 200 + 200 | 53.2 | 61.5 | 44.9 | -11.3 | +2.6 |
| chot_s1 | aug_mosaic | 30 + 200 + 0 | 61.8 | 70.6 | 53.0 | -2.7 | +11.2 |

### Trộn và chọn lọc synthetic

**thu1:** Giả thuyết là thêm ví dụ mô phỏng giúp mô hình học đa dạng hơn khi dữ liệu thật ít. So với real_only, chỉ thêm 200 synth, giữ 30 ảnh thật, không augmentation. Kết quả AP50 thật 61.0, car 70.5, person 51.5; Δ với baseline +10.4 điểm. `results/thu1_batch.jpg` có các người và xe trong cảnh mô phỏng ngày/đêm, box vẫn bao vật nhìn thấy trong mẫu. `results/thu1_misses.jpg` cho thấy nhiều xe gần tìm được, nhưng người nhỏ bên lề và cụm người xa của r028.jpg còn đỏ. Kết quả hỗ trợ thử trộn; bước kế tiếp giảm riêng lượng synth để kiểm giả thuyết ít lệch miền hơn.

**thu2:** Chỉ giảm synth từ 200 xuống 100, vẫn 30 ảnh thật và không augmentation. Giả thuyết giảm mức chi phối của mô phỏng không được ủng hộ ở seed này: AP50 thật 55.1, car 65.8, person 44.4, Δ với thu1 -5.9, với real_only +4.5. Trong `results/thu2_batch.jpg`, r059.jpg và r046.jpg xuất hiện cùng ảnh synth đêm; box ở các mẫu này không có lệch vị trí rõ. `results/thu2_misses.jpg` còn bỏ sót người ở r011.jpg và nhiều vật xa trong r028.jpg/r032.jpg. Do đó chọn lại thu1 làm gốc cho thử tỉ trọng thật. Giảm count cũng đổi tập mẫu và số epoch, nên không kết luận lượng synth thấp luôn kém trong mọi cách lấy mẫu.

**thu3:** Từ thu1, chỉ tăng real từ 1 lên 3: 90 lượt ảnh thật từ cùng 30 ảnh, cộng 200 synth; không thêm ảnh thật mới. Giả thuyết tăng tỉ trọng thật giữ mô hình bám miền thật. Kết quả AP50 thật 55.2, car 64.1, person 46.4, Δ với thu1 -5.8, với baseline +4.6. `results/thu3_batch.jpg` có r046.jpg, r052.jpg, r075.jpg cùng synth; box vẫn khớp tương đối trong mẫu đã xem, nhưng `results/thu3_misses.jpg` còn nhiều người đỏ ở r024.jpg/r028.jpg. Việc lặp lại ảnh có thể giảm đa dạng hoặc đổi lịch học theo epoch; chưa tách được nguyên nhân. Không giữ real=3, quay về thu1 và chỉ thay yếu tố lọc dữ liệu.

**loc1:** Giữ 30 ảnh thật và 200 synth; lọc theo `data/synth.csv`, loại id có night=1 hoặc fog=1, ghi mỗi id không đuôi vào `experiments/synth_exclude.txt`. Có 224 id bị loại và 224 ảnh đủ điều kiện, lấy 200 bằng pick_synth với seed 0. Cấu hình dùng thêm night=0, fog=0 để thể hiện rõ tiêu chí; không lọc rain hoặc map, không lọc theo kết quả test từng ảnh. Giả thuyết nhóm ngày không được gắn cờ sương phù hợp hơn với ảnh thật ban ngày. Kết quả AP50 thật 63.6, car 71.4, person 55.8, Δ với thu1 +2.6, với baseline +13.0. `results/loc1_batch.jpg` chủ yếu cảnh ngày, box người/xe vẫn khớp; một số ảnh vẫn mờ hoặc sáng tối khác nhau nên metadata không đồng nghĩa mọi ảnh còn lại hoàn toàn rõ. `results/loc1_misses.jpg` còn các người xa ở r028.jpg/r027.jpg. Giữ bộ lọc làm gốc, thử riêng lật ngang tiếp theo.

### Augmentation đơn giản và nâng cao

**aug_don:** Từ loc1, chỉ bật fliplr=0.5, giữ 30 ảnh thật và 200 synth đã lọc. Không có kỹ thuật nâng cao trong lượt này. Giả thuyết lật ngang giúp đa dạng hướng xe/bố cục. Kết quả AP50 thật 62.8, car 71.4, person 54.2, Δ với loc1 -0.8, với baseline +12.2. Trong `results/aug_don_batch.jpg`, một số cảnh đảo trái/phải so với loc1, người/xe và box cùng đổi hướng; chưa thấy box đứng lại ở vị trí cũ trong mẫu xem. `results/aug_don_misses.jpg` vẫn có hai người qua đường trong r024.jpg bị đỏ. Lật đơn lẻ không cải thiện AP50 chung ở lượt này; tuy vậy vẫn chạy phép đối chiếu aug_mosaic đã thiết kế để đo thêm mosaic từ cùng aug_don, không gọi lật là một cải thiện đã được chứng minh.

**aug_mosaic:** Chỉ thêm mosaic=1.0 vào aug_don, giữ fliplr=0.5 và bộ lọc với 200 synth. Giả thuyết ghép cảnh tạo tỉ lệ và ngữ cảnh đa dạng. Kết quả AP50 thật 64.5, car 70.8, person 58.3, Δ với aug_don +1.7, với baseline +13.9; đây là AP50 chung cao nhất trong các lượt seed 0. So với loc1, chỉ hơn 0.9 điểm nên bằng chứng lợi ích ròng của gói lật+mosaic còn yếu. `results/aug_mosaic_batch.jpg` có đường ghép rõ, vật bị cắt ở mép tile và tỉ lệ người đa dạng; box người nhìn thấy vẫn đi cùng vật trong mẫu. Không thể suy từ một batch rằng mọi box đều đúng. `results/aug_mosaic_misses.jpg` tìm thấy người phải r011.jpg, nhưng vẫn bỏ sót cụm người/xe nhỏ r028.jpg và người qua đường r024.jpg. Giữ làm ứng viên, thử gói FDA rồi kiểm seed khác.

**aug_style:** Từ aug_mosaic, thêm offline copies=1, style=fda, apply_to=synth: 30 ảnh thật + 200 synth gốc + 200 bản sao. Giả thuyết mượn màu từ real_train thu hẹp lệch màu, nhưng lượt này đo cả FDA và việc tăng số ảnh, không tách riêng hai hiệu ứng. Kết quả AP50 thật 53.2, car 61.5, person 44.9, Δ với aug_mosaic -11.3, với baseline +2.6. `results/aug_style_augmented.jpg` có các mảng xanh/đỏ và vùng sáng mạnh trên mặt đường/xe ở nửa phải; hình học giữ nguyên nhưng màu không giống ánh sáng tự nhiên đồng đều. `results/aug_style_batch.jpg` vẫn thấy box bám người/xe, song nhiều cảnh có mảng màu cực đoan; `results/aug_style_misses.jpg` còn dày khung đỏ ở r028.jpg/r011.jpg. Đây là nguyên nhân khả dĩ gây hại, chưa được kiểm riêng. Không giữ FDA; quay về ứng viên aug_mosaic.

**chot_s1:** Giữ cấu hình aug_mosaic, đổi seed từ 0 sang 1 dưới tên mới, không ghi đè lượt cũ: 30 ảnh thật + 200 synth đã lọc, fliplr và mosaic. Kết quả AP50 thật 61.8, car 70.6, person 53.0, Δ với aug_mosaic -2.7, với baseline seed 0 +11.2. `results/chot_s1_batch.jpg` có các tile ảnh thật/synth và box đi cùng vật, một số vật sát mép bị cắt; `results/chot_s1_misses.jpg` vẫn bỏ sót nhiều người nhỏ của r028.jpg và người r024.jpg. Seed làm đổi cả tập synth được chọn lẫn ngẫu nhiên huấn luyện; đây là kiểm độ nhạy toàn quy trình. Chưa chạy real_only seed 1 nên chênh baseline ở đây chưa phải phép đối chiếu cùng seed. Không chạy thêm để săn một seed tốt hơn.

Tất cả các lượt có nhiều hơn một epoch nên không rơi vào trường hợp một epoch không warmup nêu trong GUIDE. Các lượt có cùng 400 bước mục tiêu nhưng số ảnh khác nhau dẫn đến số epoch khác nhau. aug_mosaic/chot_s1 chạy 14 epoch, close_mosaic=3; aug_style chạy 8 epoch, close_mosaic=2. Vài epoch cuối tắt mosaic/mixup/cutmix, nên xác suất mosaic=1.0 không có nghĩa ghép ở mọi bước. Điều này và số bản sao là yếu tố cần cân nhắc khi giải thích kết quả FDA; chưa thử riêng thay iterations, imgsz hay freeze.

## 4. Kết quả và kết luận

Bảng nguyên văn từ `python scripts/lab.py compare` sau khi đưa kết quả GPU về máy:

```text
| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 50.6 | 64.6 | 36.7 | 52.2 | 80.9 | 71.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.5 | 38.8 | 26.3 | 24.6 | 81.0 | 95.5 |
| aug_mosaic | 30+200+0 | 400 | 480 | 10 | 64.5 | 70.8 | 58.3 | 53.6 | 79.6 | 99.5 |
| loc1 | 30+200+0 | 400 | 480 | 10 | 63.6 | 71.4 | 55.8 | 54.3 | 87.2 | 99.5 |
| aug_don | 30+200+0 | 400 | 480 | 10 | 62.8 | 71.4 | 54.2 | 50.0 | 82.1 | 99.7 |
| chot_s1 | 30+200+0 | 400 | 480 | 10 | 61.8 | 70.6 | 53.0 | 53.6 | 83.1 | 99.2 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 61.0 | 70.5 | 51.5 | 54.3 | 88.2 | 99.7 |
| thu3 | 90+200+0 | 400 | 480 | 10 | 55.2 | 64.1 | 46.4 | 50.7 | 77.8 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 55.1 | 65.8 | 44.4 | 51.4 | 82.6 | 100.0 |
| aug_style | 30+200+200 | 400 | 480 | 10 | 53.2 | 61.5 | 44.9 | 44.9 | 83.8 | 99.3 |
```

Cấu hình chọn: `aug_mosaic`.

Cấu hình dùng real=1, synth.count=200, lọc night=0/fog=0 và danh sách loại, fliplr=0.5, mosaic=1.0, offline rỗng, iterations=400, imgsz=480, freeze=10. AP50 thật đạt 64.5, tăng 13.9 điểm so với real_only 50.6. Car tăng 6.2, person tăng 21.6 điểm. Recall 53.6 và precision 79.6 cho thấy vẫn còn bỏ sót dù AP tăng; không dùng AP để tuyên bố mô hình tìm hết người nhỏ.

Seed 1 của cấu hình này đạt 61.8, thấp hơn seed 0 2.7 điểm, vẫn cao hơn baseline seed 0 11.2 điểm. Với hai seed, khoảng quan sát là 61.8–64.5, trung bình mô tả 63.15; chưa đủ để ước lượng độ lệch chuẩn hay khẳng định hơn loc1 một cách chắc chắn. loc1 đạt 63.6, là phương án ít augmentation hơn đáng kiểm thêm seed nếu có thời gian.

Bằng chứng bị giới hạn vì chọn cấu hình trên cùng 24 ảnh test_real dùng để so nhiều lượt: kết quả tốt nhất có thể lạc quan và overfit tập chọn. Tập ít ảnh làm phương sai lớn; phần lớn lượt chỉ có một seed, chỉ cấu hình chọn được thử thêm seed 1 và baseline chưa có seed 1. Nhãn do một người rà, có ca che khuất khó quyết định như r077.jpg. Ảnh minh họa chỉ lấy một số batch và các ảnh bỏ sót nhiều nhất, không đại diện mọi trường hợp. Chưa có kiểm định độc lập hay khoảng tin cậy. AP50 synth gần trần ở nhiều lượt không chứng minh tổng quát hóa sang miền thật.

Mức tăng 13.9 điểm là trên tập so cấu hình của bài. Chưa có kết quả trên tập riêng của Coach, vì vậy chưa khẳng định đạt điểm bonus hoặc cải thiện ít nhất 15 điểm trên tập chấm riêng. Kết luận được hỗ trợ là trộn 200 synth có lọc cùng gói lật+mosaic là ứng viên tốt nhất đã quan sát; tăng lặp thật và FDA ở cách thiết lập hiện tại không có ích. AI hỗ trợ chuẩn bị notebook, kiểm số liệu và viết bản thảo; kết quả train thực và quyết định nhãn của người dùng là nguồn bằng chứng của báo cáo.
