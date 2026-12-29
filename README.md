# fisher-lab

Kiểm chứng số học chính xác (Fraction) các con số trong abstract về
**Cumulative Fisher Protection (CFP) — bảo vệ năng lực cũ khi
post-training bằng cách co độ lệch tích lũy theo hướng nhạy cảm
Fisher** (arXiv:2612.44069, Yuming Lu, Duo Zhou, Lanran Fang, Grani A.
Hanasusanto, nộp 28/12/2026). Chỉ đọc abstract chính thức; repo này
**không** tái lập CFP gốc. Mọi mô hình đồ chơi đều ghi rõ là đồ chơi.

## Bối cảnh từ abstract

- CFP là hiệu chỉnh dạng đóng tác động lên độ lệch tích lũy từ khởi
  tạo, co mạnh nhất theo hướng hành vi được bảo vệ nhạy cảm; độ nhạy
  ước lượng một lần từ đường chéo Fisher đầu ra của model gốc trên
  prompt riêng cho từng năng lực.
- Fine-tune toán **Llama-3.2-1B-Instruct**: CFP giữ **3/4 gain
  GSM8K** và gỡ **4/5 mức tăng harmful compliance** trên SORRY-Bench.
- Cài đặt mạnh hơn: chỉ giữ **0,8 trong 5,1 điểm** gain nhưng khớp
  uniform shrinkage ở **47,2% accuracy**, đi xa trọng số **khoảng
  3 lần** mà harmful compliance thấp hơn ở **cả 5 seed** (**33,6%
  vs 46,1%** trung bình).
- Sau **5 epoch**, KL từ model gốc trên prompt an toàn held-out của
  cách chỉ sửa bước cuối **hơn 7 lần** CFP, kể cả ở cài đặt mạnh
  nhất đã thử.
- Không huấn luyện lại, một lần áp CFP lên **Qwen2.5-7B-Instruct**
  đã fine-tune Countdown nâng IFEval **12,0% → 43,3%** trong khi giữ
  **82% gain Countdown**.

Abstract không nêu: accuracy GSM8K gốc/đầy đủ trực tiếp, harmful
compliance của model gốc và ở cài đặt nhẹ, độ lớn chênh từng seed,
phương sai, số prompt ước lượng Fisher và chi phí, KL tuyệt đối,
IFEval gốc trước fine-tune Countdown, gain Countdown tuyệt đối, số
cài đặt đã quét để chọn hai cài đặt được báo.

## Phát hiện

- **Tỉ giá trao đổi cài đặt nhẹ là 3,2:** mất 1/4 gain để gỡ 4/5
  mức tăng harmful — phần rise gỡ được trên phần gain hy sinh bằng
  đúng 16/5. Nhưng "three quarters"/"four fifths" là phân số lời
  nói, độ chính xác không nêu, và harmful tuyệt đối ở cài đặt này
  không cho nên không so trực tiếp được với cài đặt mạnh.
- **Thang accuracy hàm ý:** nếu 5,1 điểm là cùng một gain thì gốc
  46,4%, fine-tune đầy đủ 51,5%, cài đặt nhẹ 50,225% (giữ 3,825
  điểm), cài đặt mạnh 47,2% chỉ giữ 8/51 ≈ 15,69% gain, hy sinh
  84,31%. Hai cài đặt được báo cách nhau rất xa trên trục gain
  (75% vs 15,69%) mà abstract không cho đường cong ở giữa.
- **Ở accuracy khớp nhau, chênh harmful 12,5 điểm là cắt tương đối
  125/461 ≈ 27,11%.** Đồ chơi tuyến tính theo khoảng cách: đi xa
  ~3 lần mà harmful thấp hơn nên harmful trên một đơn vị khoảng
  cách chỉ bằng 112/461 ≈ 24,30% của uniform shrinkage, lợi thế
  ~4,12 lần — đúng luận điểm "hướng quan trọng hơn khoảng cách",
  nhưng "about three times" không có số đo khoảng cách tuyệt đối.
- **Phần vượt baseline không xác định:** harmful của model gốc
  không nêu. Baseline đồ chơi 30% thì phần vượt còn 36/161 ≈
  22,36%; baseline 33% thì còn 6/131 ≈ 4,58% — cùng hai số
  headline, kết luận cắt phần vượt chênh gần 5 lần.
- **Thắng 5/5 seed là bằng chứng dấu:** đồ chơi tung đồng xu độc
  lập p một phía = 1/32 = 3,125%, Wilson 5/5 [56,55 ; 100]%. Tổng
  chênh 62,5 điểm-seed vẫn tương thích 4 seed chênh 0,1 và một seed
  chênh 62,1; độ ổn định từng seed không suy ra được từ trung bình.
- **KL hơn 7 lần:** CFP giữ KL dưới 1/7 ≈ 14,29% của cách chỉ sửa
  bước cuối (giảm > 85,71%); đồ chơi lãi kép đều cho hệ số mỗi
  epoch 7^(1/5) ≈ 1,476. KL tuyệt đối không nêu nên 7 lần của rất
  nhỏ hay rất lớn đều tương thích.
- **IFEval +31,3 điểm gấp 433/120 ≈ 3,61 lần, cắt 35,57% phần
  lỗi** — nhưng IFEval gốc trước Countdown không nêu: gốc đồ chơi
  80% thì chỉ hồi phục 313/680 ≈ 46,03% quãng đã mất. Giữ 82% gain
  Countdown cũng không kèm gain tuyệt đối.
- **Làm tròn:** chênh harmful thật trong [12,4 ; 12,6); tỉ lệ giữ
  mạnh 0,8/5,1 trong [14,56% ; 16,83%); 82% trong [81,5% ; 82,5%).

## Chạy

```bash
python3 -m unittest discover tests
python3 benchmarks/run_benchmarks.py
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact-arithmetic (Fraction) audit of the numbers in the Cumulative
Fisher Protection abstract (arXiv:2612.44069): keeping 3/4 of the
GSM8K gain while removing 4/5 of the harmful-compliance rise (toy
exchange ratio 16/5), a stronger setting keeping only 0.8 of 5.1
points (8/51 ≈ 15.69%) at matched 47.2% accuracy with 33.6% vs 46.1%
harmful compliance across 5 seeds despite moving ~3x farther
(per-distance toy ratio 112/461), >7x KL drift for latest-step-only
correction after 5 epochs, and IFEval 12.0% → 43.3% retaining 82% of
the Countdown gain. The excess-over-baseline cut is unidentified
without the base harmful rate (22.36% vs 4.58% remaining under toy
baselines 30%/33%). Abstract-only; no reimplementation of CFP.
