# Chạy FARR v2 trên repo STFF hiện có
Bộ code thêm một thư mục `farr_v2` vào repo đã chạy thành công FARR v1. Thực hiện các khối lệnh bên dưới **trong cùng cửa sổ PowerShell**. Các lệnh train dùng GPU và checkpoint trên máy Windows của bạn.

## 1. Giải nén tại repo và kiểm tra môi trường

Tải `FARR_v2_train.zip` vào Downloads. ZIP chứa `farr_v2/model.py` (kiến trúc), `data.py` (đọc YUV), `metrics.py` (PSNR/oracle) và `run.py` (CLI). Mở PowerShell và chạy:

```powershell
$project = 'D:\hoc tap\Lab\Project\STFF-main'
$repo = Join-Path $project 'STFF-main'
$py = 'D:\PythonEnvs\torch-gpu\Scripts\python.exe'
Set-Location -LiteralPath $repo
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\FARR_v2_train.zip" -DestinationPath $repo
& $py -c "import torch, numpy; from farc.residual import ResidualSTFF; print('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
& $py -m farr_v2.run --help
```

Kỳ vọng: CUDA True, GPU RTX 2050, CLI có manifest/diagnose/train/eval. Nếu không tìm thấy `farc`, đối chiếu `Get-Location` và `Test-Path .\farc\residual.py`. Các thao tác tiếp theo cần cả repo STFF v1 (bao gồm extension mà bản STFF của bạn sử dụng), hai checkpoint và các file YUV. Nên giữ nguyên môi trường đã chạy v1.

## 2. Xác định checkpoint và cặp YUV

```powershell
$weights = @(Get-ChildItem -LiteralPath $project -Recurse -File -Filter 'STFF_QP37_CVQE_Loss_7_600000.pth')
if ($weights.Count -ne 1) { $weights.FullName; throw 'Chon duong dan checkpoint STFF QP37 goc va gan vao $base.' }
$base = $weights[0].FullName
$a2 = Join-Path $repo 'exp\farr_yuv_pilot_20261113_163633\correction_step_0250.pth'
if (!(Test-Path -LiteralPath $a2)) { throw 'Kiem tra lai thu muc A2, buoc 250.' }
& $py -m farr_v2.run manifest --project $project --csv farr_v2_pilot.csv
Import-Csv .\farr_v2_pilot.csv | Format-Table split,name,width,height,frames
$common = @('--base',$base,'--a2',$a2,'--csv','farr_v2_pilot.csv')
```

Nếu có nhiều bản checkpoint STFF, đặt `$base` bằng đường dẫn checkpoint đã chạy pilot rồi chạy tiếp từ dòng gán `$a2`. Chọn A2 từ `farr_yuv_pilot`, vì nhánh A1 được huấn luyện với kênh cạnh bằng 0.

CSV phải có 5 dòng train (waterfall, hallmonitor, videoSRC001, videoSRC009, 11skateboarding-10) và 1 dòng val (paris). Tool tự tìm theo tên và dấu hiệu QP37 trong đường dẫn. Nếu cấu trúc máy khác hoặc có bản sao, tạo CSV UTF-8 thủ công theo mẫu sau, điền đủ sáu dòng. GT là video gốc, LQ là **YUV reconstructed từ HM**, mỗi đường dẫn chỉ dùng một lần. Đường dẫn tương đối tính từ nơi chứa CSV. Giữ đúng tên cột tiếng Anh.

```csv
split,name,gt,lq,width,height,frames
train,waterfall_352x288_260,D:\hoc tap\Lab\Project\STFF-main\train\waterfall_352x288_260.yuv,D:\hoc tap\Lab\Project\STFF-main\qp37\train\waterfall_352x288_260_qp37.yuv,352,288,260
```

Loader kiểm tra mỗi file có đúng `frames × width × height × 3/2` byte cho định dạng YUV420 planar 8-bit. Khi chạy, bộ đọc chỉ truy cập các frame/crop cần qua memmap.

## 3. Tái hiện v1 và đo oracle theo patch

```powershell
& $py -m farr_v2.run diagnose @common --frames 32 --out exp/v2_oracle
Import-Csv exp/v2_oracle/results/summary.csv | Format-Table sequence,method,psnr_y,delta_stff_db,better,worse
$fixed = (Get-Content exp/v2_oracle/best_m.txt -Raw).Trim()
```

Đối chiếu dòng STFF (khoảng 30,1958 dB), A2 (khoảng 30,1978 dB, 22 frame tăng/10 giảm). Dùng cột `psnr_y` tính từ tổng SSE trên tổng pixel. Cột `mean_frame_psnr` được xuất riêng. Hai cách lấy trung bình ra hai số khác nhau. Các frame chọn giống log v1 từ 1 đến 1063, đánh giá frame giữa của clip 3 frame tại độ phân giải gốc.

`grid_*` dùng cùng một hệ số cho toàn ảnh và toàn bộ 32 frame. `oracle32` dùng GT để chọn hệ số riêng cho từng patch 32×32 trên cùng lưới {0, 0.25, 0.5, 0.75, 1}. Lưu ý dòng `model` trong lần diagnose đầu chính là gate khởi tạo 0,5. So **oracle32 với grid tốt nhất** để xem còn bao nhiêu dư địa cho gate. Với oracle vượt rõ ở nhiều frame, chuyển sang train. Nếu mức tăng chủ yếu đến từ một frame, ưu tiên kiểm tra thêm sequence validation. Nếu STFF/A2 không khớp, kiểm tra CSV, QP, thứ tự GT/LQ, checkpoint và đúng 32 frame trước khi phân tích v2.

`oracle_patch_counts.csv` lưu số patch chọn từng hệ số. Hai file NPZ cho frame 446 và 891 chứa ma trận hệ số oracle, chênh lệch sai số bình phương từng pixel (A2 trừ STFF) và correction. Số dương trong bản đồ sai số biểu thị A2 làm xấu pixel đó.

## 4. Train thử 30 bước rồi train pilot 300 bước

```powershell
& $py -m farr_v2.run train @common --phase gate --seed 2026 --steps 30 --every 30 --frames 2 --fixed-m $fixed --out exp/v2_smoke30
Import-Csv exp/v2_smoke30/train.csv | Select-Object -First 3
```

Kiểm tra loss và gradient hữu hạn, gate ban đầu bằng 0,5, các bước tiếp theo có gradient khác 0, có `best.pth`. Hai frame ở smoke chỉ kiểm tra chương trình. Tên thư mục đầu ra phải mới. Nếu chạy lại, chọn tên khác để bảo toàn kết quả.

```powershell
& $py -m farr_v2.run train @common --phase gate --seed 2026 --steps 300 --every 50 --frames 32 --fixed-m $fixed --out exp/v2_gate300
```

Pilot khởi động lại từ A2 bước 250. Crop 64×64, batch 1, Y chuẩn hóa [0,1], 3 frame đầu vào, loss Charbonnier trên dự đoán **frame giữa trước clamp**, Adam LR 1e-4. Gate nhận feature trước qenet + Y nén + (STFF−Y nén), tổng 130 kênh ở STFF_L. CNN 1×1 rồi 3×3 rồi 1×1 và sigmoid tạo bản đồ M theo pixel. Lớp cuối trước sigmoid khởi tạo weight và bias bằng 0. Dự đoán là STFF + M × correction. P1 giữ cả STFF và A2 cố định. Cấu hình dùng FP32 như pilot.

- `train.csv` chứa loss, chuẩn gradient, trung bình/độ lệch chuẩn của gate và VRAM PyTorch trong bước train.
- `val_0050`, …, `val_0300` chứa kết quả 32 frame. Lưu `step_XXXX.pth` và `best.pth`. Chọn best theo ΔPSNR-Y validation trung bình đều giữa các sequence đã khai báo.
- `settings.json` ghi tham số và SHA-256 hai checkpoint. Mỗi checkpoint v2 lưu correction và gate, dùng lại STFF ngoài. `--init` là khởi tạo một lượt train mới từ trọng số đã lưu rồi đặt lại optimizer.

## 5. Nạp lại best và đọc kết quả

```powershell
& $py -m farr_v2.run eval @common --ckpt exp/v2_gate300/best.pth --fixed-m $fixed --frames 32 --out exp/v2_gate_eval
Import-Csv exp/v2_gate_eval/results/summary.csv | Format-Table method,psnr_y,delta_stff_db,better,worse
```

So bốn dòng **STFF**, **A2 gốc**, **fixed** (A2 × hệ số chung chọn trên validation phát triển) và **model** (v2). Đối chiếu cả số frame giảm và chênh lệch PSNR. Các file NPZ của eval có `gate` theo từng pixel, `correction` và `mse_delta` (model trừ STFF). Ví dụ xem gate frame 891 nếu máy đã có matplotlib:

```powershell
& $py -c "import numpy as np, matplotlib.pyplot as p; z=np.load('exp/v2_gate_eval/results/paris_352x288_1065_891.npz'); p.imshow(z['gate'],vmin=0,vmax=1); p.colorbar(); p.show()"
```

Nếu gate gần hằng, hãy so với fixed và xem `gate_std` trong `frames.csv`. Nếu ΔPSNR trung bình dương nhưng nhiều frame xấu thêm, xem riêng hai frame 446/891 và kết quả từng sequence. Giá trị +0,02 dB là mốc mục tiêu nội bộ, kết quả thực đo nằm trong CSV.

## 6. Train chung và chạy đối chứng tương ứng

Chỉ thực hiện khi đã đánh giá P1. Cả hai lượt dưới đây khởi động cùng checkpoint P1, seed, crop và số bước bổ sung. Trong control, M được ép bằng 1. Cả hai cùng cập nhật correction, chỉ joint cập nhật thêm gate.

```powershell
$start = 'exp/v2_gate300/best.pth'
& $py -m farr_v2.run train @common --phase joint --init $start --steps 300 --every 50 --frames 32 --seed 2026 --fixed-m $fixed --out exp/v2_joint300
& $py -m farr_v2.run train @common --phase control --init $start --steps 300 --every 50 --frames 32 --seed 2026 --fixed-m $fixed --out exp/v2_control300
```

Khi mở rộng, tạo bản sao CSV và thêm các sequence theo split đã chốt. Dùng ít nhất hai sequence validation bổ sung khác nội dung và một sequence test riêng. Với `$common` trỏ tới CSV mới, lặp cùng giao thức qua seed 2026/2027/2028 với thư mục kết quả riêng. Nếu common A2 giữ nguyên, ghi rõ các seed đo độ biến thiên của giai đoạn v2. Giữ hệ số fixed đã chốt trên validation. Chọn cấu hình và checkpoint bằng validation, sau đó đánh giá test:

```powershell
# Thay CSV và checkpoint bằng bản đã khóa sau quá trình validation.
& $py -m farr_v2.run eval --base $base --a2 $a2 --csv farr_v2_expanded.csv --ckpt exp/v2_joint300/best.pth --split test --fixed-m $fixed --frames 32 --out exp/v2_test_final
```

Thêm `--ssim` vào lệnh eval nếu đã có `scikit-image`. SSIM-Y dùng miền [0,1], trọng số Gaussian sigma 1,5, covariance quần thể, trung bình theo frame. Với `--frames 32`, số đo áp dụng cho tối đa 32 frame trung tâm lấy mẫu trên mỗi sequence. `model_ms_mean` đo thời gian forward có đồng bộ GPU, gồm lượt đầu và không gồm đọc YUV; `model_peak_mib` là đỉnh cấp phát PyTorch trong forward. Nếu full HD thiếu VRAM, trước hết hoàn thiện pilot trên `paris`. Giảm số frame chỉ giảm số lần forward; giảm độ phân giải hoặc chia tile sẽ đổi giao thức và cần đo lại cả STFF/A2 theo cùng cách.

**Phạm vi kiểm tra của bộ code.** Đã chạy chẩn đoán, huấn luyện gate, joint, control và nạp checkpoint đánh giá bằng PyTorch CPU, với chính wrapper v1 và backbone/YUV giả lập. Các giá trị tham chiếu trên paris lấy từ pilot của dự án. Kết quả v2 thật cần chạy với dữ liệu và trọng số của bạn.
