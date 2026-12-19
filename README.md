# rank-lab

Mô phỏng đồ chơi của **Ranking trên đồ thị tổng quát**, từ bài báo
*Ranking Beats 1 − 1/e on General Graphs* (Derakhshan & Yu,
arXiv:2612.27531, nộp 16/12/2026).

> **English summary.** A pure-Python toy simulation of Ranking on
> general graphs (arXiv:2612.27531): sample a uniformly random
> permutation of all vertices, process vertices in that order, match
> each unmatched vertex to its first available neighbour in the same
> order. The paper proves an approximation ratio of at least 0.635 —
> the first randomised greedy matching algorithm to beat
> 1 − 1/e ≈ 0.632 on general graphs, improving 0.560 and separating
> Ranking from RDO (upper bound 0.625) and FRanking (upper bound
> 0.5671); it also yields 0.635 for stochastic query-commit matching
> under arbitrary edge correlations and 0.683 for odd girth ≥ 129.
> Here expectations are exact by permutation enumeration (n ≤ 9) and
> Monte Carlo beyond. Main findings: the obvious first-vertex subset
> DP does **not** compute Ranking — conditioning on the first vertex's
> partner biases its other neighbours late, so the DP actually
> computes random-order FRanking, whose value lies within ±0.015
> (ratio units) of Ranking but on either side, so it bounds nothing.
> Worst-case search descends from 0.7917 (exhaustive, n ≤ 5) through
> 0.7583 (n = 6, DP-screened + exact re-evaluation) to ≈ 0.756
> (hill-climbed, n = 12, MC), still far above the 0.635 guarantee —
> the extremal graphs are dense cores with pendant-like attachments,
> not odd cycles (C3/C5/C7 are always optimal, C9 is 0.9722, while
> bipartite P8 is 0.8416). Randomising both orders matters exactly as
> the separation says: worst-order FRanking drops to 0.6667–0.7812 and
> toy-RDO to 0.6250–0.7604 on graphs where Ranking gets 0.79–0.84,
> while IRP (random edge order) trails Ranking on every graph tested
> and deterministic greedy worst case is 0.5–0.75. Structure-aware
> variants beat oblivious Ranking in the toy regime: minimum-degree
> preference reaches 0.9167–1.0000, and biasing ranks toward
> low-degree vertices (Plackett–Luce weights 1/(deg+1)) lifts ratios
> by 0.02–0.10, while biasing toward high degree costs up to 0.16.
> Discretised ranks with random tie-breaking reproduce Ranking
> *exactly* at any number of levels (the induced total order is a
> uniform permutation); fixed id tie-breaking destroys it
> (0.7917 → 0.5000 at one level). In stochastic query-commit matching,
> perfect correlation at fixed marginals is far worse than
> independence (ratio 0.8389 vs 0.8932–0.9794), which is exactly the
> regime the paper's correlation-robust 0.635 covers.

## Bài báo nói gì

Ranking (Karp–Vazirani–Vazirani, STOC 1990) gốc cho online bipartite
matching: thứ tự đỉnh offline ngẫu nhiên, đỉnh online đến ghép với
hàng xóm khả dụng đầu tiên theo thứ tự đó — tỉ số cạnh tranh tối ưu
`1 − 1/e` khi thứ tự đến đối kháng, `0,696` khi đến ngẫu nhiên đều.
Mở rộng tự nhiên lên đồ thị tổng quát: hoán vị ngẫu nhiên đều của
**mọi** đỉnh, xử lý theo thứ tự đó, đỉnh chưa ghép ghép với hàng xóm
khả dụng đầu tiên theo cùng thứ tự. Tương đương: mỗi đỉnh rút rank
đều độc lập trong `[0,1)`, xử lý tăng dần theo rank, ghép với hàng
xóm chưa ghép có rank thấp nhất.

Kết quả chính (số tác giả công bố, chưa tự tái lập ở quy mô thật):

- **Ranking đạt ít nhất 0,635 trên đồ thị tổng quát**, cải thiện mốc
  0,560 trước đó và lần đầu vượt `1 − 1/e ≈ 0,632` trong họ greedy
  ngẫu nhiên. Vượt luôn cận trên 0,625 của RDO (random decision order,
  preference đối kháng) và 0,5671 của FRanking (decision order đối
  kháng, preference ngẫu nhiên) — tách hẳn Ranking khỏi hai thuật
  toán cổ điển: ngẫu nhiên hoá **cả hai** thứ tự mới là điểm chịu lực.
- **Stochastic query-commit matching: 0,635** (trước 0,573), đúng cả
  khi hiện diện cạnh tương quan tùy ý, vì Ranking không cần biết phân
  phối; thời gian chạy cải thiện `Õ(n⁴) → O(n+m)`.
- **Odd girth lớn thì tỉ số tăng**: odd girth ≥ 129 đạt 0,683 (trước
  0,615); giới hạn odd girth → ∞ khớp số LP bipartite của Mahdian–Yan.
- Kỹ thuật: rời bỏ primal-dual/gain-sharing của các phân tích trước,
  dùng factor-revealing LP trên profile của đỉnh trong đồ thị đã xoá
  đối tác tối ưu của nó (rank của đỉnh, của đối tác Ranking, của
  "backup").

## Mô phỏng ở đây

Python thuần, không phụ thuộc ngoài. Kỳ vọng Ranking **chính xác**
bằng liệt kê mọi hoán vị (`n ≤ 9`, số hữu tỉ `Fraction`), Monte Carlo
kèm sai số chuẩn cho `n` lớn hơn. Oracle `μ(G)` (matching lớn nhất)
bằng DP tập con. Các thuật toán lân cận tính chính xác bằng DP điều
kiện bước đầu tiên — và đây là chỗ bẫy chính của lab:

**Bẫy DP tập con.** Điều kiện hoá đỉnh đầu tiên `v` và đối tác `u`
(hàng xóm rank thấp nhất của `v`) **không** để lại thứ tự ngẫu nhiên
đều trên các đỉnh còn lại: các hàng xóm khác của `v` bị điều kiện
rank sau `u`, nên lệch về cuối. DP tập con hiển nhiên (đỉnh đầu đều,
đối tác đều trong hàng xóm, đệ quy) vì thế tính một thuật toán khác —
FRanking với decision order ngẫu nhiên đều. Trên `G(8; 0,35)` ngẫu
nhiên, giá trị DP lệch khỏi Ranking thật trong khoảng
`[−0,0148; +0,0125]` (đơn vị tỉ số), cả hai phía, trung bình
`+0,0006` — gần nhưng không chặn được phía nào. Lab giữ cả hai và
đặt tên đúng.

- `ranking_expected` — chính xác, liệt kê hoán vị; `ranking_expected_mc`
  — Monte Carlo + sai số chuẩn.
- `franking_random_order_expected` — DP tập con nói trên (đặt tên đúng).
- `franking_expected` / `franking_worst` — decision order cố định /
  đối kháng chọn order tệ nhất (liệt kê `n!` order).
- `rdo_expected` / `rdo_worst` — bản đồ chơi: decision order ngẫu
  nhiên, một preference order chung đối kháng (bài báo cho phép
  preference riêng từng đỉnh, nên bản này chỉ có thể hiền hơn).
- `irp_expected` — cạnh đến thứ tự ngẫu nhiên đều (random edge greedy).
- `greedy_expected_preference` — decision order ngẫu nhiên, preference
  xác định theo bậc nhỏ nhất/lớn nhất trong đồ thị còn lại.
- `ranking_expected_weighted` — rank lệch Plackett–Luce (trọng số
  `w_v`, rank `U_v^{1/w_v}`), chính xác theo xác suất hoán vị.
- `ranking_expected_discrete(_fixed_tiebreak)` — rank rời rạc `L` mức,
  phá hoà ngẫu nhiên hoặc cố định theo id.
- `query_commit_expected` — stochastic query-commit: kịch bản hiện
  diện cạnh có xác suất, Ranking mù phân phối.
- `exhaustive_worst` / `hill_climb_worst` — săn đồ thị tệ nhất: liệt
  kê toàn bộ `n ≤ 5`, sàng lọc bằng DP + đánh giá lại chính xác ở
  `n = 6`, hill-climbing với số ngẫu nhiên chung (common random
  permutations) cho `n = 8, 10, 12`.

Chạy test và benchmark:

```bash
python3 -m unittest discover -s tests   # 24 test
python3 benchmarks/bench_rank.py        # 15 bảng, ~163 giây
```

## Phát hiện (đồ chơi, kiểm chứng được)

1. **Đồ thị cực trị không phải chu trình lẻ.** `C3/C5/C7` luôn tối ưu
   (tỉ số 1,0), `C9` còn 0,9722, trong khi đường đi hai phía `P8` chỉ
   0,8416 và Petersen (odd girth 5) 0,8406 (MC). Odd girth một mình
   không quyết định độ khó ở quy mô đồ chơi; lõi dày + đỉnh treo mới
   là cấu trúc tệ: đồ thị tệ nhất toàn cục `n ≤ 5` là tam giác + một
   đỉnh treo + một đỉnh cô lập (0,7917), `n = 6` sàng lọc+chính xác
   cho 0,7583, hill-climb `n = 12` cho ≈0,756 (MC) — vẫn xa trên mốc
   bảo đảm 0,635 và cận trên 0,727 của bài báo, đúng như kỳ vọng vì
   cực trị thật cần gadget lớn.
2. **Ngẫu nhiên hoá cả hai thứ tự là điểm chịu lực**, khớp tách biệt
   của bài báo: trên các đồ thị Ranking đạt 0,79–0,84, FRanking
   worst-order tụt 0,6667–0,7812, RDO đồ chơi worst-preference tụt
   0,6250–0,7604, IRP thua Ranking mọi đồ thị đã thử
   (0,7333–0,9722), greedy xác định worst-case 0,5–0,75. Phân phối
   FRanking theo decision order trải rộng (worst5: min 0,6667, mean
   0,7917, max 1,0) — thứ tự quyết định là nơi đối kháng cắn.
3. **Biết cấu trúc thì thắng mù**: preference bậc nhỏ nhất đạt
   0,9167–1,0000 (tối ưu trên worst5, C9, tam giác+treo,
   clique4+treo), preference bậc lớn nhất tụt 0,6250–0,9464. Lệch
   rank về đỉnh bậc thấp (`w = 1/(deg+1)`) nâng tỉ số +0,02…+0,10
   (clique4+treo: 0,8193 → 0,9218); lệch về bậc cao (`w = deg`) trừ
   tới −0,16 (0,8193 → 0,6560). Ranking gốc mù cấu trúc nên để lại
   nhiều trên bàn ở đồ thị có đỉnh treo rõ rệt — nhưng đó là ngoài mô
   hình query-commit mù của bài báo.
4. **Rời rạc hoá rank: phá hoà quyết định tất cả.** Rank rời rạc `L`
   mức + phá hoà ngẫu nhiên cho kỳ vọng **bằng đúng** Ranking liên
   tục với mọi `L` (thứ tự toàn phần cảm sinh là hoán vị đều, Ranking
   chỉ phụ thuộc thứ tự đó). Phá hoà cố định theo id thì sụp:
   worst5 từ 0,7917 xuống 0,5000 (`L=1`), 0,6250 (`L=2`), 0,7070
   (`L=4`); tam giác+treo 0,8389 → 0,6667/0,7344/0,7826. Cài đặt
   Ranking bằng rank nguyên ít bit + tie-break theo id là tự phá bảo
   đảm.
5. **Tương quan cạnh là chế độ khó của query-commit.** Cùng marginal
   `p`, hiện diện độc lập cho tỉ số 0,9794/0,9365/0,8932 tại
   `p = 0,25/0,5/0,75`, còn tương quan hoàn hảo all-or-nothing giữ
   0,8389 mọi `p` — đúng chế độ bài báo nhấn mạnh bảo đảm 0,635 vẫn
   đứng vững khi tương quan tùy ý.
6. **Đồ thị ngẫu nhiên dễ hơn worst-case nhiều**: `G(8,p)` tỉ số
   trung bình 0,878–0,942, min trên 25 đồ thị mỗi `p` vẫn ≥ 0,784;
   regular `n=12` trung bình 0,874 (3-regular) → 0,910 (5-regular);
   cây ngẫu nhiên 0,907. Hai phía ngẫu nhiên cùng số cạnh kỳ vọng có
   min cao hơn đồ thị tổng quát (0,8398 vs 0,7843) dù mean thấp hơn
   một chút (0,9287 vs 0,9401) — phía hai phía bảo vệ đuôi tệ.
7. **Chi phí chính xác**: liệt kê hoán vị `n=9` mất 2,21 giây/đồ thị,
   Monte Carlo 20.000 lượt 0,22 giây với sai số chuẩn ~0,003, DP tập
   con (của FRanking) 1,6 ms — nhưng DP nhanh đó tính sai thuật toán
   nếu tưởng là Ranking (mục bẫy ở trên).

## Giới hạn

Đồ chơi `n ≤ 12`, không tái lập chứng minh 0,635 hay LP của bài báo;
số liệu bài báo trích dẫn chưa tự kiểm chứng ở quy mô thật. RDO ở đây
là bản rút gọn một preference order chung. Hill-climb dùng ước lượng
số ngẫu nhiên chung khi tìm, đo lại bằng exact/MC khi báo. v0.2 dự
kiến: DP profile/backup kiểu bài báo để tính kỳ vọng chính xác cho
`n` lớn hơn, gadget cực trị hướng cận trên 0,727, odd girth sweep
bằng đồ thị incidence, và query-commit thích ứng có thông tin xác
suất để so với Ranking mù.
