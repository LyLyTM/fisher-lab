"""In các bảng kiểm chứng số học cho abstract arXiv:2612.44069."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fisher_lab.core import (
    mild_tradeoff,
    implied_accuracy_ladder,
    harmful_gap,
    excess_ratio,
    seed_sign_evidence,
    wilson,
    kl_drift,
    ifeval_recovery,
    rounding_intervals,
)


def pct(fr):
    return f"{float(fr) * 100:.2f}%"


def main():
    print("== 1. Cài đặt nhẹ: giữ 3/4 gain, gỡ 4/5 rise ==")
    t = mild_tradeoff()
    print(f"gain hy sinh {t['gain_sacrificed']} ({pct(t['gain_sacrificed'])}), "
          f"rise còn {t['rise_residual']} ({pct(t['rise_residual'])}), "
          f"tỉ giá trao đổi đồ chơi {t['exchange_ratio']} = {float(t['exchange_ratio']):.2f}")

    print("\n== 2. Thang accuracy hàm ý (giả định cùng gain 5,1 điểm) ==")
    a = implied_accuracy_ladder()
    print(f"gốc {float(a['baseline']):.1f}% | mạnh {47.2}% (giữ {a['strong_kept_fraction']} "
          f"~ {pct(a['strong_kept_fraction'])} gain) | nhẹ {float(a['mild_accuracy']):.3f}% "
          f"| fine-tune đầy đủ {float(a['full_finetune']):.1f}%")

    print("\n== 3. Harmful compliance ở accuracy khớp 47,2% ==")
    h = harmful_gap()
    print(f"33,6 vs 46,1: chênh {float(h['diff_points']):.1f} điểm, cắt tương đối "
          f"{h['relative_cut']} ~ {pct(h['relative_cut'])}")
    print(f"đồ chơi theo khoảng cách (đi xa ~3x): harmful/đơn vị = {h['per_distance_ratio']} "
          f"~ {pct(h['per_distance_ratio'])} của uniform, lợi thế {float(h['per_distance_advantage']):.3f}x")
    for b in (0, 20, 30, 33):
        print(f"  baseline harmful đồ chơi {b}%: phần vượt còn {excess_ratio(b)} ~ {pct(excess_ratio(b))}")

    print("\n== 4. Thắng 5/5 seed ==")
    s = seed_sign_evidence()
    lo, hi = wilson(5, 5)
    print(f"p dấu một phía đồ chơi {s['sign_p_one_sided']} = {pct(s['sign_p_one_sided'])}; "
          f"Wilson 5/5 [{lo * 100:.2f} ; {hi * 100:.2f}]%")
    print(f"tổng chênh {float(s['total_diff_points']):.1f} điểm-seed; cực trị tương thích: "
          f"4 seed chênh 0,1 + 1 seed chênh {float(s['extreme_split_example'][1]):.1f}")

    print("\n== 5. KL drift sau 5 epoch ==")
    k = kl_drift()
    print(f"latest-step-only > 7x CFP: CFP < {k['cfp_share_ceiling']} ~ {pct(k['cfp_share_ceiling'])} "
          f"của latest-only, giảm > {pct(k['reduction_floor'])}; hệ số/epoch đồ chơi "
          f"{k['per_epoch_factor_toy']:.4f}")

    print("\n== 6. IFEval Qwen2.5-7B: 12,0 -> 43,3%, giữ 82% gain Countdown ==")
    r = ifeval_recovery(original_ifeval=80)
    print(f"+{float(r['gain_points']):.1f} điểm, gấp {r['ratio']} ~ {float(r['ratio']):.3f}x, "
          f"cắt lỗi {r['error_cut']} ~ {pct(r['error_cut'])}")
    print(f"nếu IFEval gốc đồ chơi 80%: hồi phục {r['recovery_fraction_toy']} "
          f"~ {pct(r['recovery_fraction_toy'])} quãng đã mất")

    print("\n== 7. Khoảng làm tròn ==")
    ri = rounding_intervals()
    lo, hi = ri["strong_kept_interval"]
    print(f"chênh harmful trong [{float(ri['harm_diff_interval'][0]):.1f} ; "
          f"{float(ri['harm_diff_interval'][1]):.1f}); giữ mạnh trong "
          f"[{pct(lo)} ; {pct(hi)}); giữ Countdown trong [81,50% ; 82,50%)")


if __name__ == "__main__":
    main()
