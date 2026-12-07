# STFF_L → CNN hậu xử lý (1.985 tham số): bộ khởi động thực nghiệm

**Trạng thái:** Mã thử nghiệm, **chưa chạy trên dataset QP37 thật** vì chưa có video/frames, RAW và checkpoint STFF_L trong nguồn đã cung cấp. Không được diễn giải các kiểm tra synthetic là kết quả PSNR thật.

## 0. Giả thuyết và kiến trúc

`S_t = STFF_L(compressed video)` được tạo và lưu **một lần**; CNN học `Cθ(S_t)`, tạo `Yhat_t = S_t + Cθ(S_t)`; nhãn `Y_t^RAW`. Backbone **không nằm trong training loop**. Các lớp:

```
S_t (B,1,H,W)
  └─ Conv3×3 1→32 + ReLU
      └─ Depthwise Conv3×3 32→32 (groups=32)
          └─ Conv1×1 32→32 + ReLU
              └─ Conv3×3 32→1   = Cθ(S_t)
S_t + Cθ(S_t) = Yhat_t
```

Tổng tham số với bias: **1.985**. Lớp Conv cuối khởi tạo toàn 0 nên `Yhat_t=S_t` đúng tại step 0. Hàm mất mát `MSE(Yhat_t, YRAW)`. Không có Laplacian/gate ở thử nghiệm này.

## 1. Cài đặt (trong terminal VSCode/WSL/Linux)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python run.py smoke
```

`smoke` kiểm tra 1.985 tham số, phép cộng identity, tiling có halo 3px và gradient trên mẫu synthetic. Nó **không** kiểm tra hiệu quả trên video thật.

## 2. Sắp xếp dữ liệu KHÔNG re-encode

Y là float32 **[0,1]**, một file `.npy` shape `(H,W)` cho mỗi frame, cùng hình học và chỉ số.

```text
data/qp37/
  train/
    <video_train_1>/
      stff_y/000000.npy 000001.npy ...
      raw_y/000000.npy 000001.npy ...
    <video_train_2>/ ...   # tổng 5 video train của thí nghiệm cũ
  val/
    Paris/
      stff_y/000000.npy ...
      raw_y/000000.npy ...
  probe/
    Animals/
      stff_y/000000.npy ...
      raw_y/000000.npy ...
  full/
    <7 video>/ ...         # tùy chọn: full 2.166 frame để kiểm chứng cuối
```

- Dùng **đúng** 5 video train từ nghiên cứu trước, không lấy frame Paris/Animals vào train.
- `stff_y`: ảnh Y **STFF_L đã khôi phục**, không phải Y của video QP37 mới giải mã và không phải RGB.
- Nếu ảnh STFF chưa lưu, chạy **inference STFF_L một lần**, thêm đoạn trong `scripts/save_stff_output_example.py` để lưu float32 `.npy`. Không nhúng STFF trong vòng lặp training CNN.
- Nếu RAW là `.yuv` planar YUV420p8/p10le hiện có, `export_yuv_y.py` chỉ **đọc/tách Y**, không encode. Phải giữ nguyên cách chuẩn hóa Y và thứ tự frame từ pipeline cũ. Nếu data đã là `.npy` thì bỏ qua.
- Tránh lưu 8-bit PNG đầu ra STFF vì làm tròn có thể làm hỏng các hiệu số PSNR rất nhỏ. Nếu video có bit depth/limited-range khác quy ước, cần điều chỉnh có kiểm chứng trước khi chạy.

## 3. Sinh manifest từng split

```bash
python prepare_manifest.py --data-root data/qp37 --split train --out manifests/train.csv
python prepare_manifest.py --data-root data/qp37 --split val --max-per-video 32 --out manifests/paris32.csv
python prepare_manifest.py --data-root data/qp37 --split probe --max-per-video 32 --out manifests/animals32.csv
```

Các CSV có `video,frame,base,gt`. Script báo lỗi nếu `stff_y/` và `raw_y/` không trùng danh sách frame. `--max-per-video 32` là **32 frame đầu theo tên tệp**; để trùng chính xác 32 frame của thí nghiệm cũ, **chỉnh CSV thành cùng danh sách frame** nếu trước đây đã chọn theo cách khác.

## 4. Cổng chất lượng dữ liệu: reproduce baseline

Theo đề xuất, baseline tham chiếu toàn chuỗi là **Paris 30.216815 dB** và **Animals 35.201756 dB**. Các số này là mốc lịch sử để kiểm tra, **không phải kết quả tái hiện của bộ code mới**. Vì là toàn chuỗi, phải dùng manifest *toàn chuỗi*, không dùng Paris32/Animals32 để so mốc này.

```bash
python prepare_manifest.py --data-root data/qp37 --split val --out manifests/paris_full.csv
python prepare_manifest.py --data-root data/qp37 --split probe --out manifests/animals_full.csv
python run.py verify --data-root data/qp37 --manifest manifests/paris_full.csv --expected 30.216815 --tol 0.0001 --out runs/paris_baseline.csv
python run.py verify --data-root data/qp37 --manifest manifests/animals_full.csv --expected 35.201756 --tol 0.0001 --out runs/animals_baseline.csv
```

**DỪNG nếu baseline không khớp.** Kiểm tra Y extraction, thứ tự/đếm frame, dữ liệu QP37, range `[0,1]`, checkpoint STFF_L, xử lý tile/border, PSNR mean-per-frame so với pooled-MSE, clip và cách làm tròn. Tham số `--shave 0` mặc định, cần đặt theo **thực nghiệm cũ** nếu có crop biên. Mốc `--tol` 1e-4 dB là *ngưỡng phát hiện sai khác*, không bảo đảm hai metric protocol đã giống nhau tuyệt đối.

## 5. Thử nghiệm nhanh: overfit 16 crop cố định

```bash
python run.py train --train manifests/train.csv --data-root data/qp37 \
  --mode overfit --fixed-crops 16 --steps 400 --batch 8 --crop 64 \
  --lr 0.0001 --out runs/overfit16
```

So sánh `Initial fixed-crop MSE` với `Final fixed-crop MSE`. Nếu không giảm, kiểm tra gradient, frame pairing, normalizations, LR và shape; không chạy 3000 bước trong trường hợp này. Đây là **sanity check trên crop train**, không phải chứng cứ cải thiện ngoài mẫu.

## 6. Train chính 3000 bước

```bash
python run.py train --train manifests/train.csv --val manifests/paris32.csv \
  --probe manifests/animals32.csv --data-root data/qp37 \
  --steps 3000 --batch 8 --crop 64 --lr 0.0001 --seed 42 \
  --out runs/main_seed42
```

- Mẫu batch lấy **cân bằng theo video** (uniform video rồi uniform frame), tổng số crop được lấy là **24.000** lượt tại step=3000.
- Checkpoint: `step_00000.pt`, `step_00300.pt`, `step_01000.pt`, `step_03000.pt` và `best.pt`.
- `best.pt` được chọn theo **PSNR-Y trên Paris validation** (không nhìn Animals để chọn); Animals chỉ là probe phát hiện suy giảm và cũng là dữ liệu đã tham gia phát triển, **chưa phải independent test**.
- Mỗi mốc ghi `training_log.csv`, `val_step_*.csv`, `probe_step_*.csv`; các `.json` chứa thống kê PSNR theo video.
- Nếu tăng steps lên 10.000, hiện code **train từ đầu** và lưu thêm mốc 10.000; không có chức năng resume optimizer. Để tiết kiệm GPU khi cần resume, nên bổ sung resume trước khi chạy dài.

## 7. Đánh giá toàn chuỗi và 7 video

```bash
python run.py evaluate --data-root data/qp37 --manifest manifests/paris_full.csv \
  --checkpoint runs/main_seed42/best.pt --out runs/main_seed42/paris_full_eval.csv
python run.py evaluate --data-root data/qp37 --manifest manifests/animals_full.csv \
  --checkpoint runs/main_seed42/best.pt --out runs/main_seed42/animals_full_eval.csv
python prepare_manifest.py --data-root data/qp37 --split full --out manifests/full_7.csv
python run.py evaluate --data-root data/qp37 --manifest manifests/full_7.csv \
  --checkpoint runs/main_seed42/best.pt --out runs/main_seed42/full_7_eval.csv
```

Báo cáo từng video: `N frames`, `PSNR baseline`, `PSNR CNN`, `ΔPSNR`, `# frames tốt hơn`, `ms/frame`. `ms/frame` là runtime đo sơ bộ, gồm overhead Python/transfer/tile, không phải thời gian chuẩn tối ưu. Khi so speed giữa các mô hình phải benchmark nhất quán trên cùng máy.

**Chú ý:** CNN có 7×7 receptive field (halo 3 px). `run.py` suy luận tile có chồng halo để **tránh đường nối tile**; đây là cách suy luận cho CNN, không nhất thiết trùng cách STFF_L vốn tạo ảnh S. Các phép metric phải giữ nguyên theo baseline lịch sử.

## 8. Ma trận thực nghiệm sau lượt chạy đầu

| ID | Kiến trúc | Trạng thái |
|---|---|---|
| B0 | STFF_L (không CNN) | Baseline, cần tái hiện |
| E1 | STFF_L + CNN (1.985 params), 3k steps | Thực nghiệm đầu tiên |
| E2 | E1 10k steps nếu val còn tăng | Chỉ khi cần |
| E3 | Đánh giá E1/E2 trên 7 video, nhiều seed | Chưa chạy |
| E4 | CNN checkpoint đóng băng trên backbone thứ hai | Sau khi E1 có tín hiệu |
| E5 | Fixed scaling và learned gate trên cùng correction | Chỉ khi cần |

Đề xuất này tách bạch kết quả cũ, giả thuyết và thí nghiệm chưa thực hiện. **Không tuyên bố CNN mới cải thiện PSNR trước khi có kết quả thực trên frame thật.**

## 9. Xuất đồ thị để làm báo cáo

```bash
python plot_logs.py --log runs/main_seed42/training_log.csv --out-dir runs/main_seed42/plots
```

Hai file `training_loss.png` và `validation_delta.png` dùng chính dữ liệu CSV đã ghi. Đường Animals là **probe**, không phải căn cứ chọn checkpoint.
