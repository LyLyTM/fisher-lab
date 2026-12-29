"""Kiểm chứng số học chính xác (Fraction) cho abstract arXiv:2612.44069.

Chỉ đọc abstract chính thức của "Where the Policy Moves Matters:
Capability Preservation via Cumulative Fisher Protection in
Post-Training" (Yuming Lu, Duo Zhou, Lanran Fang, Grani A. Hanasusanto,
nộp 28/12/2026). Không tái lập Cumulative Fisher Protection gốc.
Mọi mô hình đồ chơi đều ghi rõ là đồ chơi.
"""

from fractions import Fraction
import math

# --- Số liệu nguyên văn từ abstract ---
KEEP_GAIN_MILD = Fraction(3, 4)          # giữ 3/4 gain GSM8K (cài đặt nhẹ)
RISE_REMOVED_MILD = Fraction(4, 5)       # gỡ 4/5 mức tăng harmful compliance
TOTAL_GAIN_POINTS = Fraction(51, 10)     # 5,1 điểm GSM8K gained
KEPT_STRONG_POINTS = Fraction(8, 10)     # cài đặt mạnh giữ 0,8 điểm
MATCHED_ACCURACY = Fraction(472, 10)     # 47,2% accuracy khớp uniform shrinkage
DISTANCE_RATIO = Fraction(3)             # đi xa "about three times"
HARM_CFP = Fraction(336, 10)             # 33,6% harmful compliance trung bình
HARM_UNIFORM = Fraction(461, 10)         # 46,1% uniform shrinkage trung bình
SEEDS = 5                                # thắng cả 5 seed
EPOCHS = 5                               # sau 5 epoch
KL_RATIO_FLOOR = Fraction(7)             # KL latest-step-only > 7x CFP
IFEVAL_BEFORE = Fraction(120, 10)        # 12,0%
IFEVAL_AFTER = Fraction(433, 10)         # 43,3%
COUNTDOWN_RETAINED = Fraction(82, 100)   # giữ 82% gain Countdown


def mild_tradeoff():
    """Cài đặt nhẹ: mất 1/4 gain, còn 1/5 mức tăng harmful.

    Tỉ giá trao đổi đồ chơi: phần rise gỡ được trên phần gain hy sinh
    = (4/5)/(1/4) = 16/5 = 3,2.
    """
    return {
        "gain_sacrificed": 1 - KEEP_GAIN_MILD,
        "rise_residual": 1 - RISE_REMOVED_MILD,
        "exchange_ratio": RISE_REMOVED_MILD / (1 - KEEP_GAIN_MILD),
    }


def implied_accuracy_ladder():
    """Suy thang accuracy GSM8K nếu 5,1 điểm là cùng một gain.

    Cài đặt mạnh giữ 0,8 điểm và đạt 47,2% nên accuracy gốc hàm ý
    46,4%, fine-tune đầy đủ 51,5%, cài đặt nhẹ giữ 3/4 x 5,1 = 3,825
    điểm nên 50,225%. Abstract không nêu trực tiếp ba số này; phép
    suy giả định "the 5.1 points gained" là gain của cùng thí nghiệm
    Llama-3.2-1B-Instruct.
    """
    baseline = MATCHED_ACCURACY - KEPT_STRONG_POINTS
    return {
        "baseline": baseline,
        "full_finetune": baseline + TOTAL_GAIN_POINTS,
        "mild_kept_points": KEEP_GAIN_MILD * TOTAL_GAIN_POINTS,
        "mild_accuracy": baseline + KEEP_GAIN_MILD * TOTAL_GAIN_POINTS,
        "strong_kept_fraction": KEPT_STRONG_POINTS / TOTAL_GAIN_POINTS,
        "strong_sacrificed_fraction": 1 - KEPT_STRONG_POINTS / TOTAL_GAIN_POINTS,
    }


def harmful_gap():
    """Chênh harmful compliance ở accuracy khớp nhau 47,2%."""
    diff = HARM_UNIFORM - HARM_CFP
    return {
        "diff_points": diff,
        "relative_cut": diff / HARM_UNIFORM,
        "ratio": HARM_CFP / HARM_UNIFORM,
        # Đồ chơi tuyến tính theo khoảng cách: CFP đi xa 3x mà harmful
        # thấp hơn, nên harmful trên một đơn vị khoảng cách chỉ bằng
        # (33,6/3)/46,1 = 112/461 của uniform shrinkage.
        "per_distance_ratio": (HARM_CFP / DISTANCE_RATIO) / HARM_UNIFORM,
        "per_distance_advantage": HARM_UNIFORM / (HARM_CFP / DISTANCE_RATIO),
    }


def excess_ratio(baseline_harm):
    """Tỉ lệ phần harmful vượt baseline còn lại, theo baseline giả định.

    Abstract không nêu harmful compliance của model gốc, nên tỉ lệ
    phần vượt (excess) không xác định: baseline đồ chơi 30% cho
    3,6/16,1 = 36/161 ~ 22,36%; baseline 33% cho 0,6/13,1 = 6/131
    ~ 4,58%. Cùng hai số headline, kết luận "cắt bao nhiêu phần
    vượt" chênh gần 5 lần.
    """
    b = Fraction(baseline_harm)
    return (HARM_CFP - b) / (HARM_UNIFORM - b)


def seed_sign_evidence():
    """Thắng 5/5 seed: bằng chứng dấu, không phải độ lớn từng seed.

    Đồ chơi tung đồng xu độc lập: p một phía = 1/32 = 3,125%.
    Tổng chênh trung bình 12,5 điểm x 5 seed = 62,5 điểm-seed vẫn
    tương thích 4 seed chênh 0,1 và một seed chênh 62,1.
    """
    diff = HARM_UNIFORM - HARM_CFP
    return {
        "sign_p_one_sided": Fraction(1, 2 ** SEEDS),
        "total_diff_points": diff * SEEDS,
        "extreme_split_example": (Fraction(1, 10), diff * SEEDS - 4 * Fraction(1, 10)),
    }


def wilson(k, n, z=1.959963984540054):
    """Khoảng Wilson đồ chơi cho k/n."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def kl_drift():
    """KL latest-step-only > 7x CFP sau 5 epoch.

    CFP giữ KL dưới 1/7 ~ 14,29% của cách chỉ sửa bước cuối, tức
    giảm > 85,71%. Đồ chơi lãi kép đều theo epoch: hệ số mỗi epoch
    7^(1/5) ~ 1,476. KL tuyệt đối không nêu nên 7x của rất nhỏ hay
    rất lớn đều tương thích.
    """
    return {
        "cfp_share_ceiling": 1 / KL_RATIO_FLOOR,
        "reduction_floor": 1 - 1 / KL_RATIO_FLOOR,
        "per_epoch_factor_toy": float(KL_RATIO_FLOOR) ** (1 / EPOCHS),
    }


def ifeval_recovery(original_ifeval=None):
    """IFEval 12,0 -> 43,3% giữ 82% gain Countdown (Qwen2.5-7B).

    +31,3 điểm, gấp 433/120 ~ 3,608x, cắt 31,3/88 ~ 35,57% phần lỗi.
    Nhưng IFEval gốc trước fine-tune Countdown không nêu: nếu gốc đồ
    chơi 80% thì phần hồi phục chỉ (43,3-12)/(80-12) = 313/680
    ~ 46,03% quãng đã mất. Gain Countdown tuyệt đối cũng không nêu
    nên 82% của gain nhỏ hay lớn đều tương thích.
    """
    gain = IFEVAL_AFTER - IFEVAL_BEFORE
    out = {
        "gain_points": gain,
        "ratio": IFEVAL_AFTER / IFEVAL_BEFORE,
        "error_cut": gain / (100 - IFEVAL_BEFORE),
        "countdown_sacrificed": 1 - COUNTDOWN_RETAINED,
    }
    if original_ifeval is not None:
        out["recovery_fraction_toy"] = gain / (Fraction(original_ifeval) - IFEVAL_BEFORE)
    return out


def rounding_intervals():
    """Khoảng tương thích làm tròn của các số một chữ số thập phân.

    Chênh harmful 46,1 - 33,6 = 12,5 nằm trong [12,4 ; 12,6).
    Tỉ lệ giữ mạnh 0,8/5,1 nằm trong [0,75/5,15 ; 0,85/5,05)
    ~ [14,56% ; 16,83%). 82% nguyên nằm trong [81,5% ; 82,5%).
    "Three quarters"/"four fifths"/"about three times" là phân số
    lời nói, độ chính xác không nêu.
    """
    return {
        "harm_diff_interval": (Fraction(124, 10), Fraction(126, 10)),
        "strong_kept_interval": (Fraction(75, 515), Fraction(85, 505)),
        "countdown_retained_interval": (Fraction(815, 1000), Fraction(825, 1000)),
    }
