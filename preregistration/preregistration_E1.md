# Chốt thiết kế và tiêu chí thí nghiệm bài 1 (E1-0 đến E1-8)

Lập lúc: 30/11/2026, trước khi chạy bất kỳ thí nghiệm nào dưới đây. Máy chạy: máy chủ GPU NVIDIA L40S, thư mục `~/jsac_paper1`. Simulator: `repo_github/phy_sim` của bài 3DGS, không sửa; mã mới chỉ gọi từ ngoài.

Các mục đánh dấu **[chọn]** là chỗ kế hoạch ghi "[cần chốt]"; giá trị dưới đây do người chạy thí nghiệm chọn, cần nhóm tác giả duyệt lại. Nếu nhóm đổi một giá trị, thí nghiệm liên quan phải chạy lại, không sửa tiêu chí sau khi đã thấy kết quả.

## Quy ước chung

- Kênh: Model A (độc lập giữa các slot) cho E1-0 đến E1-3; Model B (AR(1), ρ = exp(-(T_f/τ_c)^{5/3})) cho E1-4, E1-6, E1-7.
- Trường quang được chiếu lên 13 cổng ℓ = -6..6 cho 8 mode phát ℓ = ±1..±4; mọi cấu hình lấy cột và hàng từ cùng một màn pha (số ngẫu nhiên chung, so sánh ghép cặp giữa cấu hình).
- Bộ đánh giá cận: hai phía (Mệnh đề 2), 399 nút (200 log từ 1e-14 tới 0,1; 200 tuyến tính tới 1 - 1e-9). Con số "cận" báo cáo luôn là cận trên U_K. Gauss - Laguerre chỉ dùng để so sánh độ chính xác.
- Cận siết (Mệnh đề 3): dạng M×M, y_c ∈ {2; 2,5; 3; 3,5}, chứng chỉ là min của cận ZF và các cận siết.
- Ghi mọi kết quả ra JSON kèm hạt giống, cỡ mẫu, số màn pha, phiên bản NumPy/SciPy.
- Dưới 30 sự kiện độc lập (đếm theo màn pha có sự kiện) thì báo cáo nhưng không kết luận.

## E1-0. Tính lại các bảng sơ bộ

Chạy lại bốn điểm của Bảng II, III bản nháp (T6R11 σ_R² = 2,5 lệch -10 dB; T6R11 1,0 lệch -15 dB; T8R11 2,5 lệch -5 dB; T8R8 2,5 lệch 0 dB) bằng bộ đánh giá hai phía và cận siết dạng M×M, cỡ mẫu 4×10⁴ màn pha × 25 lần rút nhấp nháy (T8R8: 2×10⁴ × 25). Khoảng tin cậy 95% bằng bootstrap theo màn pha (2.000 lần). Không có tiêu chí đạt; đây là số thay cho bảng sơ bộ.

## E1-1. Tính hợp lệ (Monte Carlo trực tiếp, không dùng bao hàm)

- Điểm: T6R11, T8R11, T8R8 × σ_R² ∈ {0,5; 1,0; 2,5} × độ lệch SNR ∈ {0; -5; -10} dB; 4×10⁶ màn pha × 25 lần rút mỗi điểm (10⁸ mẫu kênh).
- Tập bảo vệ: (-1,+1), (-2,+2), (-2,+1), (±1,±2), lặp (r = 1); MDS (4,2) trên (±1,±2).
- Kiểm tra tất định: đếm số mẫu mà MMSE mất dữ liệu nhưng ZF không mất. **Tiêu chí: bằng 0 ở mọi điểm.**
- Tiêu chí hợp lệ: với mỗi điểm có ≥ 30 sự kiện MMSE, hiệu (MMSE MC - cận) không dương có ý nghĩa: cận dưới của khoảng bootstrap 95% một phía theo màn pha của (MMSE - cận) ≤ 0. Chỉ cần một điểm vi phạm là ghi "không đạt" và báo cáo.

## E1-2. Độ chặt theo N_r - M ở cùng mức xác suất

- Ước lượng xác suất mất của MMSE bằng lấy mẫu theo trọng số hai tầng: (1) chọn màn pha theo tỷ lệ U_K(C) từ một kho 10⁶ màn pha; (2) với màn pha đã chọn, rút X theo phân phối tỷ lệ với cận trên từng ô và rút Y theo luật có điều kiện của sự kiện ZF mất dữ liệu, gán trọng số chính xác. Ước lượng này không chệch cho P_MMSE (dựa vào bao hàm MMSE ⊆ ZF, đã kiểm ở E1-1).
- Kiểm tra không chệch: ở các điểm E1-1 có ≥ 300 sự kiện MMSE, ước lượng IS và MC trực tiếp phải khớp trong khoảng 95% kết hợp. Không khớp thì không dùng IS.
- Cấu hình: T8R8, T8R9, T8R10, T8R11, T8R13 (N_r - M = 0..5) và T6R6, T6R8, T6R11 (0, 2, 5); σ_R² ∈ {1,0; 2,5}; lưới SNR bước 2,5 dB; 10 lần lặp độc lập (kho màn pha riêng) mỗi điểm; sai số chuẩn tương đối ≤ 0,2.
- So sánh ở mức P_MMSE ∈ {10⁻⁴; 10⁻⁵; 10⁻⁶} bằng nội suy theo SNR (log P tuyến tính từng đoạn).
- Tiêu chí phát biểu quy luật: chỉ viết "tỷ số giảm theo N_r - M" nếu ở cả ba mức và cả hai họ cấu hình (M = 8, M = 6), tỷ số giảm đơn điệu theo N_r - M. Không đạt thì báo cáo số, không phát biểu quy luật.
- Cổng của kế hoạch: tỷ số ≤ 3 với N_r - M ≥ 5. Báo cáo đạt/không đạt.

## E1-3. Mã MDS

- (|R|, r): (4,1), (4,2), (4,3) trên (±1,±2); (6,1), (6,2), (6,3) trên ±1..±3; cấu hình T8R11, T6R11, T8R8; σ_R² = 2,5; cùng phương pháp E1-1 (hợp lệ) và E1-2 (độ chặt).
- Tiêu chí hợp lệ như E1-1.

## E1-4. Thông tin kênh trễ

- Giả thiết (A5) **[chọn]**: máy thu biết riêng C, X, Y của slot t - τ (tách lý tưởng); sai số ước lượng chỉ đặt lên Ĉ: Ĉ = C ⊙ (1 + σ_e·W), W chuẩn tắc độc lập, cắt về ≥ 0. Đây là giả thiết lý tưởng hóa và sẽ ghi rõ trong bài. (Đã thay bằng (A5') trước khi chạy E1-4; xem nhật ký sai lệch, mục 9.)
- Lưới: τ ∈ {1; 2; 5} slot; τ_c ∈ {2,5; 10} ms; σ_e ∈ {0; 0,01; 0,05}; ε ∈ {10⁻²; 10⁻³}.
- Cấu hình cố định: T8R11 và T6R11 với tập (-1,+1) và (±1,±2), σ_R² = 2,5, SNR lệch -10 dB (T6R11) và -5 dB (T8R11) để có slot gần ngưỡng ε.
- Bảng hiệu chỉnh hình học: cận hợp (union bound) theo từng mode: π̂ = Σ_n π̂_n(η, ô của δ̂_n²). Ô theo phân vị của δ̂_n² với biên {0; 10⁻⁴; 10⁻³; 0,01; 0,03; 0,1; 0,2; 0,3; 0,4; 0,5; 0,6; 0,7; 0,8; 0,9; 1}; η ∈ {0,05; 0,1; 0,2; 0,3; 0,4; 0,5; 0,6; 0,7; 0,8; 0,9; 0,95}; Clopper - Pearson một phía, ζ = 0,05 chia Bonferroni cho số (ô × η) của mỗi bảng. Dữ liệu hiệu chỉnh: 10⁶ chuỗi Model B độc lập mỗi τ_c (hạt giống riêng, không trùng dữ liệu đánh giá).
- Dữ liệu đánh giá: 4.000 chuỗi độc lập × 250 slot mỗi τ_c (10⁶ slot), hạt giống khác.
- Thống kê kiểm định: với mỗi chuỗi c, D_c = Σ_t 1{slot có chứng chỉ}·(1{mất} - B̄_t). Các chuỗi độc lập. **Tiêu chí (A6) đạt:** kiểm định z một phía trên trung bình D_c không bác bỏ H0 "trung bình ≤ 0" ở mức 5%. Báo cáo thêm tần suất vi phạm thực so với ε và biểu đồ độ tin cậy (tần suất mất theo thập phân vị của chứng chỉ).
- Đối chứng bắt buộc: thay luật có điều kiện bằng luật biên (không điều kiện) và bỏ biên hình học; kỳ vọng là vi phạm.

## E1-5. Thời gian

- Bản C (`cert_core.c`, gcc -O3, một lõi) trên CPU máy chủ: thời gian một chứng chỉ ZF (|R| = 2 và 4), cận siết, MDS, phần trễ. Jetson TX2 không có trong đợt này; ghi "chưa đo".
- Ngân sách **[chọn]**: phần cấp phát được dùng 200 µs mỗi slot 1 ms trên một lõi. Báo cáo số lần gọi mỗi slot của tập ứng viên ở E1-6 và tổng thời gian; đạt nếu ≤ 200 µs.

## E1-6. Cấp phát

- Phần cứng cố định: bộ tách 11 cổng (ℓ = -5..5). Tập mode hoạt động: ±1..±4 (8), ±1..±3 (6), ±1,±2 (4). Mức công suất π ∈ {1; 0,71; 0,5}. Tập bảo vệ: các cặp (-1,+1), (-2,+2), (-2,+1), (-1,+2), (-3,+3) khi có mode, (±1,±2) lặp, MDS (4,2) trên (±1,±2), MDS (6,3) trên ±1..±3. Tốc độ danh định R(u) = |M_u| - |R_u| + r_u luồng.
- Ràng buộc công suất trung bình **[chọn]**: P̄ = 0,75 P_max. V ∈ {1; 10; 100}. ε ∈ {10⁻²; 10⁻³}. τ = 1, σ_e = 0,01, τ_c ∈ {2,5; 10} ms, σ_R² = 2,5 tại SNR thiết kế.
- Chỉ số: thông lượng trung bình, tỷ lệ từ chối ϱ, tần suất mất trên slot có chứng chỉ (kiểm định như E1-4), công suất trung bình.
- Đối chứng: (a) bảo đảm dài hạn: hàng đợi ảo trên xác suất mất trung bình, xác suất lấy từ thống kê biên của từng cấu hình (kiểu bộ lập lịch bài 3DGS); (b) cắm thẳng: cận Định lý 1 tại hình học trễ, luật biên, không biên; (c) conformal: hiệu chỉnh ngưỡng λ trên điểm số cắm thẳng sao cho tần suất mất trên dữ liệu hiệu chỉnh ≤ ε (kiểm soát rủi ro conformal), cùng lượng dữ liệu hiệu chỉnh với bảng hình học.

## E1-7. Conformal

Gộp vào E1-6 (đối chứng c). Báo cáo lượng dữ liệu hiệu chỉnh và tần suất vi phạm có điều kiện sau một slot mất.

## E1-8. Kiểm chéo split-step

Dùng simulator split-step của bài 3DGS ở cấu hình và σ_R² mà nó hỗ trợ; so sánh cận (tính từ ma trận ghép công suất và hệ số nhấp nháy tách từ trường split-step, nếu tách được) với MC của MMSE trên cùng mẫu. Nếu simulator không cho tách C và nhấp nháy, báo cáo "không kiểm được (A2) bằng split-step" và chỉ so sánh tổng xác suất mất. Tiêu chí: cận không thấp hơn MC có ý nghĩa (như E1-1).

## Ứng dụng 3DGS

Không làm trong đợt này. Đề xuất bỏ mục ứng dụng khỏi bản nộp TWC.

## Nhật ký sai lệch so với bản chốt (ghi trong quá trình chạy, 30/11/2026)

1. Lỗi mã đã sửa. Hàm SINR của MMSE trên GPU (`gpu_channel.sinr_mmse`) lúc đầu tính sai công thức (1/(d·snr) - 1 thay vì snr/d - 1). Lỗi được phát hiện ở phép thử nhỏ của IS trước khi có kết quả E1-1 nào; ba tiến trình E1-1 đã dừng, xóa kết quả và chạy lại. Hàm sửa khớp `oamfso.sinr_mmse` tới sai số tương đối 3×10⁻¹⁴; phép so này nằm trong `gpu_channel.check_equivalence`.
2. E1-0 gộp vào E1-1. Bốn điểm của bảng sơ bộ được tính lại trong E1-1 với cỡ mẫu lớn hơn (4×10⁶ màn pha × 25 thay vì 4×10⁴ × 25); thêm độ lệch SNR -15 dB cho mọi cấu hình.
3. E1-1 thêm cận dưới có chứng chỉ (Mệnh đề 4, y_ℓ ∈ {0,3; 0,5; 0,7}). Cận siết và cận dưới chỉ tính trên 1/4 số khối (10⁶ màn pha), so ghép cặp với MC trên đúng các khối đó; cận ZF và MC vẫn trên toàn bộ 10⁸ mẫu. Lý do: thời gian chạy. Quyết định trước khi có kết quả.
4. E1-2: 400 khối 10⁴ màn pha, nhóm lặp 40 khối (10 nhóm, tổng 4×10⁶ màn pha thay vì 10⁷). Lưới SNR chọn bằng quy tắc cố định trong `make_grid.py`, viết trước khi chạy IS. Tập MDS chỉ tính trên T8R11, T6R11, T8R8 như E1-3.
5. E1-4: chứng chỉ đánh giá với bộ 100 nút (vẫn là cận trên hợp lệ, chỉ lỏng hơn 400 nút). Bảng hiệu chỉnh dùng cận hợp theo từng mode, biến đặc trưng là δ̂²_n của mode đó.
6. E1-5: lần đo đầu theo thời gian thực (wall-clock) cho 5 trên 20.000 slot vượt 200 µs ở τ_c = 2,5 ms, ε = 10⁻² (lớn nhất 892 µs). Tiêu chí ≤ 200 µs như đã chốt vì vậy KHÔNG đạt theo thời gian thực. Sau khi thấy kết quả này, người chạy thêm hai thứ: (a) đo thời gian CPU của luồng, cho thấy các đỉnh do hệ điều hành chiếm lõi trên máy chủ dùng chung (thời gian CPU lớn nhất 170 µs ở mọi tổ hợp); (b) quy tắc hạn chót 180 µs chuyển sang cấu hình dự phòng. Cả hai là bổ sung sau khi xem kết quả, phải ghi rõ như vậy trong bài.
7. E1-6/E1-7: dữ liệu hiệu chỉnh của conformal và của xác suất tĩnh p̂(u) là 500 chuỗi × 1.000 slot (5×10⁵ slot), ít hơn dữ liệu của bảng hình học (10⁶ chuỗi). Đối chứng dài hạn dùng hàng đợi ảo trên tổn thất quan sát được.
8. E1-8: dữ liệu split-step chỉ có mẫu hỏng ở SNR vận hành (2×10⁴ lần truyền, biến thể tt), nên chỉ so tần suất mất với cận của mô hình Zernike, đúng phương án dự phòng.

## E1-9. Số mũ small-ball của hỏng đồng thời (bổ sung ngày 30/11/2026, chốt trước khi chạy)

Mục đích: kiểm chứng định lý bậc phân tập của bảo vệ trên nhiều mode (Định lý 2 trong main.tex).

- Đại lượng: với mỗi cấu hình T8R8, T8R9, T8R10, T8R11, T6R8, T6R11 (σ_R² = 2,5) và mỗi tập F (cặp (-1,+1), (-2,+2), (-2,+1); tứ (±1,±2)), phân bố của max_{n∈F} δ_n(C) (khoảng cách tới không gian các cột còn lại) và max_{n∈F} δ'_n(C) (khoảng cách tới không gian các cột ngoài R, R = F).
- Mẫu: 10⁸ màn pha (10⁴ khối × 10⁴), hạt giống 9801; lưu tần suất trên lưới log ε từ 10⁻⁶ tới 1.
- Ước lượng số mũ: độ dốc cục bộ của log P(max ≤ ε) theo log ε trên 1,5 thập phân thấp nhất có ít nhất 30 sự kiện, khoảng tin cậy theo phương pháp delta.
- Tiêu chí phù hợp lý thuyết: với mỗi cấu hình và tập F có điểm IS (E1-2) ở SNR cao nhất mà CV ≤ 0,2, độ dốc MMSE đo được phải nằm trong [½·min{α, β, κ̂} - 2·SE, ½·min{α, kβ, κ̂'} + 2·SE], với SE là sai số chuẩn kết hợp của độ dốc và của số mũ. Nếu độ dốc ở SNR cao nhất chưa ổn định (đổi hơn 20% giữa hai cặp điểm cuối) thì ghi "chưa tới tiệm cận", không kết luận.

## E1-10. Cái giá của chứng chỉ so với oracle (bổ sung ngày 30/11/2026, chốt trước khi chạy)

- Trạng thái: 1.000 trạng thái dừng của Model B mỗi τ_c ∈ {2,5; 10} ms, σ_R² = 2,5, SNR thiết kế, τ = 1, σ_e = 0,01; cùng 66 ứng viên của E1-6.
- Oracle: biết z_{t-1}, X_{t-1}, Y_{t-1} chính xác; với mỗi trạng thái rút 10⁵ tương lai (z_t, X_t, Y_t) theo Model B và đếm số lần MMSE mất dữ liệu của từng ứng viên. Ứng viên "oracle-đạt" nếu cận trên Clopper - Pearson 95% một phía của tần suất mất ≤ ε.
- Chỉ số: tỷ lệ từ chối của oracle (không ứng viên nào oracle-đạt), tỷ lệ từ chối của bộ chứng chỉ trên cùng trạng thái, tốc độ danh định của ứng viên được chọn (Q = 0, V = 1) dưới oracle và dưới bộ chứng chỉ, ε ∈ {10⁻²; 10⁻³}.
- Không có tiêu chí đạt/không đạt; đây là phép đo cái giá. Kiểm tra nhất quán: mọi ứng viên bộ chứng chỉ nhận phải có tần suất mất oracle không vượt ε có ý nghĩa (một phía, 5%); vi phạm thì báo cáo.

## E1-6b. Bộ giám sát lúc chạy (bổ sung ngày 30/11/2026, trước khi E1-6 chạy)

- Trên mỗi chuỗi và mỗi chính sách có tuyên bố độ tin cậy (của bài, cắm thẳng, conformal): M_t = trung bình theo λ ∈ {0,25; 0,5; 1; 2} của tích (1 + λ(1{mất} - B_t)) trên các slot được nhận, B_t = giá trị chính sách dựa vào (chứng chỉ, giá trị cắm thẳng), chặn trên bởi ε. Báo động khi M_t ≥ 1/δ, δ = 0,05.
- Kỳ vọng theo lý thuyết (Mệnh đề 7): nếu chứng chỉ đúng, tỷ lệ chuỗi báo động ≤ 5%. Báo cáo tỷ lệ chuỗi báo động và trung vị thời điểm báo động cho từng chính sách.
9. Thay (A5) bằng (A5') trước khi chạy E1-4, E1-6, E1-10 (quyết định ngày 30/11/2026, trước khi có kết quả các thí nghiệm này). Máy thu đo G bằng pilot và công suất thu I_n = X·Y_n của từng sóng mang bằng một tap trước bộ tách mode; C = G·diag(1/I). Phần nhấp nháy dùng phân phối hậu nghiệm GIG của X theo I, kẹp theo 16 khoảng con trên ±7 độ lệch chuẩn của ln X. E1-4 báo cáo ba phương pháp: quan sát được (A5'), biết hết trạng thái (A5 cũ) và cắm thẳng. Phép thử ngày 30/11 trên 4×10⁴ trạng thái: chứng chỉ (A5') lớn hơn bản (A5) 1,11 lần (J = 32) đến 1,24 lần (J = 16) tính trên giá trị trung bình. Lý do: (A5) không hiện thực được vì máy thu không tách được C khỏi I từ G; tổng cột của G không đủ vì phần năng lượng thu được trên 11 cổng η_n dao động 0,02 - 0,78.

## E1-11. Hằng số tiệm cận (bổ sung ngày 30/11/2026, chốt trước khi chạy)

- E[Ξ^α] cho ZF và MMSE, R∞ = E[Ξ_ZF^α]/E[Ξ_MMSE^α], cấu hình T6R11, T8R11, T8R8, T6R8, T8R9, T8R10, các tập (-1,+1), (-2,+2), tứ lặp, MDS(4,2), MDS(6,3); σ_R² ∈ {1,0; 2,5}; 200 khối × 5.000 màn pha × 10 lần rút Y.
- Mệnh đề 9 chỉ áp dụng khi α < min{κ, β}. Nếu E1-9 cho κ̂ ≤ α ở một cấu hình và tập, hằng số của cấu hình đó không được báo cáo như hằng số tiệm cận (kỳ vọng có thể vô hạn), chỉ báo cáo chẩn đoán đuôi.
- Tiêu chí phù hợp: khi Mệnh đề 9 áp dụng, γ₀^{α/2}·P ước lượng bằng IS (E1-2) ở hai điểm SNR cao nhất có CV ≤ 0,2 nằm trong khoảng [0,5; 2] lần giá trị dự đoán; ngoài khoảng này ghi "chưa tới tiệm cận hoặc không phù hợp".

## E1-8b. Kiểm chứng trên split-step GPU (bổ sung ngày 30/11/2026, chốt trước khi phân tích)

- Dữ liệu: 10⁶ lần truyền split-step (bản GPU của simulator bài 3DGS, cùng vật lý; kiểm chéo với bản CPU: outage T8R8 0,2365 trên 2.000 mẫu so với 0,228 trên 2×10⁴), σ_R² = 2,5, hạt giống 9002; lưu G_tt (13×8) và công suất trong khẩu độ P_ap theo sóng mang.
- Phân tích 1 (hợp lệ không điều kiện): ở các độ lệch SNR 0, -5, -10, -15 dB, tần suất mất của MMSE trên split-step so với cận E_C[B] của mô hình Zernike cộng Gamma-Gamma (lấy từ E1-1). Tiêu chí: không vượt cận có ý nghĩa (một phía 5%, chỉ ở điểm có ≥ 30 sự kiện).
- Phân tích 2 (theo từng lần truyền): C = G_tt·diag(1/P_ap), chứng chỉ U_400(C) theo mô hình; biểu đồ độ tin cậy (tần suất mất thực theo thập phân vị của chứng chỉ). Tiêu chí như E1-4: tổng (mất - chứng chỉ) không dương có ý nghĩa.
- Phân tích 3 (giả thiết mô hình): chỉ số nhấp nháy của P_ap so với 1/α + 1/β + 1/(αβ) của mô hình; tương quan giữa P_ap và δ_n(C) (kiểm (A2)).
- Không đổi kết luận theo kết quả: nếu không đạt thì báo cáo chứng chỉ của mô hình không hợp lệ trên split-step ở điểm đó và nêu lý do.

## E1-12. Mô hình thời gian theo bậc Zernike (bổ sung ngày 30/11/2026, chốt trước khi chạy)

- ρ_j = exp(-(c·(n_j+1)·T_f/τ_c)^{5/3}) cho thành phần z_j (n_j là bậc bán kính của hệ số j); c chọn sao cho Σ_j var_j·ρ_j / Σ_j var_j = ρ của Model B (var_j theo Noll). Nhấp nháy giữ AR(1) với ρ của Model B.
- Chạy lại: bảng hình học (E1-4 calib), E1-4 eval, E1-6 và E1-10 với mô hình này, cùng hạt giống, τ_c ∈ {2,5; 10} ms. Báo cáo cạnh kết quả Model B; không thay thế.
10. E1-5 chạy lại với chứng chỉ quan sát được (A5'), 5.000 slot mỗi tổ hợp thay vì 20.000 vì tham chiếu Python của phiên bản này nặng hơn khoảng 16 lần. Bản C thêm hai tối ưu không đổi quyết định: tính lười vị trí nút theo góc và bộ nút, và thử chứng nhận trước với 4 khoảng con (gộp từ 16). Phép thử 300 slot trước khi chạy: trùng 100% quyết định, trung vị 29 µs, phân vị 99% 122 µs, tối đa 802 µs thời gian CPU, tức vượt ngân sách 200 µs ở slot xấu nhất; quy tắc hạn chót áp dụng như bản trước.
11. Giảm cỡ do tranh chấp GPU (quyết định 30/11/2026 lúc 12:45 UTC, sau khi có kết quả E1-4, E1-10 τ_c = 10 ms và E1-11 σ_R² = 2,5, nhưng trước khi xem bất kỳ kết quả nào của E1-6, E1-2 và E1-9; E1-9 đã lưu kết quả từng phần trên đĩa nhưng chưa được mở). E1-6: phần chạy chính 500 chuỗi × 1.000 slot thay vì 2.000 × 1.000. E1-2/E1-3: 150 khối 10⁴ màn pha mỗi σ_R² (10 nhóm lặp 15 khối) thay vì 400. E1-12 (mô hình Taylor): hoãn; chỉ báo cáo phép thử nhỏ ngày 30/11 (tần suất vi phạm biên gần như không đổi so với Model B). E1-9: để chạy tiếp, phân tích trên số màn pha đạt được khi các thí nghiệm khác xong và ghi rõ cỡ mẫu. E1-11: kết quả cho thấy đuôi cực nặng (sai số chuẩn xấp xỉ giá trị trung bình), theo tiêu chí đã chốt không báo cáo như hằng số tiệm cận.
12. Số hạng hình học phân tầng (quyết định 30/11/2026 lúc 14:10 UTC, sau khi xem kết quả E1-10 ở τ_c = 2,5 ms: oracle từ chối 0% ở cả hai ε, chứng chỉ biên đơn từ chối 30% ở ε = 10⁻² và 100% ở ε = 10⁻³). Thay min theo một biên η cộng cận hợp theo mode bằng phân tầng tỷ số r = min_{n∈R} δ²_n(C_t)/δ̂²_n với 15 ngưỡng c ∈ {1,5; 1,2; 1,0; 0,9; 0,8; 0,7; 0,6; 0,5; 0,4; 0,3; 0,2; 0,1; 0,05; 0,02; 0,01}; bảng Clopper - Pearson theo từng tập R (ô theo phân vị của min_{n∈R} δ̂²_n, cùng biên phân vị như trước), ζ = 0,05 chia Bonferroni. Đây là thay đổi phương pháp sau khi thấy kết quả; bài báo cáo cả hai phiên bản (biên đơn và phân tầng) trên cùng dữ liệu. E1-6 với chứng chỉ biên đơn bị dừng giữa chừng (phần hiệu chỉnh khoảng 70%) và chạy lại với chứng chỉ phân tầng; E1-4 và E1-10 được đánh giá lại trên cùng trạng thái và hạt giống.
13. Bảng phân tầng hiệu chỉnh với 4×10⁶ chuỗi Model B mỗi τ_c (hạt giống 9311), lớn hơn 10⁶ của bảng biên đơn. Lý do: phép thử nhỏ (6×10⁴ chuỗi) cho thấy sàn Clopper - Pearson của ô (khoảng 2×10⁻³) chặn mọi chứng nhận ở ε = 10⁻³. Kết quả phép thử ở ε = 10⁻², τ_c = 2,5 ms, 3.000 trạng thái: tỷ lệ chứng nhận tăng từ 0,285 lên 0,889 (M6, cặp (-1,+1)), 0,071 lên 0,771 (M8, cặp), 0,278 lên 0,988 (M4, lặp trên bốn mode).
14. Cài đặt phiên bản phân tầng (30/11/2026, trước khi có kết quả nào của bảng 4×10⁶ chuỗi). Ba thay đổi chỉ về tốc độ, không đổi giá trị: (a) 15 mức c được xếp chồng vào chiều lô trong một lần gọi (`alloc_common.strat_levels`), cùng phép tính như gọi từng mức; (b) phần hiệu chỉnh của E1-6 (conformal, p̂) không tính chứng chỉ, vì hai đại lượng này chỉ dùng giá trị cắm thẳng và tổn thất; (c) E1-4 đánh giá lại chỉ với phương pháp phân tầng và cắm thẳng (biến môi trường STRAT_ONLY), cùng hạt giống 9401, nên chuỗi trạng thái trùng với lần chạy trước và kết quả của chứng chỉ biên đơn, genie lấy từ lần chạy đó. Bản C có thêm nhánh phân tầng: trọng số w_k = Ĝ(c_{k-1}) - Ĝ(c_k), chứng nhận khi Σ w_k U_k + Ĝ(c_K) ≤ ε, loại sớm khi tổng riêng phần của L đã vượt ε; quyết định phải trùng bản tham chiếu Python như E1-5.
15. Bộ C phân tầng (30/11/2026, sau khi đo thời gian trên 400 slot thử với bảng 4×10⁶ chuỗi; đây là thay đổi sau khi xem kết quả thời gian, phải nói rõ trong bài). Lần đo đầu: trung vị 46 µs, phân vị 99% 14 ms thời gian CPU, hạn chót 180 µs cắt 24% số slot. Bốn thay đổi: (a) đánh giá các mức c theo ba bước (mức ka có Ĝ ≤ ε/2 và mức kb có Ĝ < 1/2; thêm các mức có w_k ≥ 0,05ε; mọi mức), mức chưa tính được chặn trên và dưới bằng mức kề nhờ tính đơn điệu theo c; (b) Φ đọc từ bảng 2¹⁶ điểm trên [-9, 9] với làm tròn có hướng (lên cho U, xuống cho L), cùng lập luận như Mệnh đề 6; (c) cận dưới từ 4 khoảng con thô với góc dưới (x_{4c+3}, I/x_{4c+1}) để loại sớm; (d) quy tắc anytime khi có hạn chót: chứng nhận cấu hình dự phòng trước, quét nhanh mọi ứng viên theo thứ tự mục tiêu với phép thử rẻ nhất để có ứng viên đương nhiệm, khi hết giờ dùng ứng viên đương nhiệm đã được chứng nhận thay vì cấu hình dự phòng không có bảo đảm. (a)-(c) không đổi quyết định khi không có hạn chót (kiểm trên 400 slot: trùng 100%); (d) chỉ đổi quyết định ở slot bị hạn chót cắt, và vẫn chọn trong tập đã chứng nhận. Thử trên 400 slot τ_c = 10 ms, ε = 10⁻³, máy chủ đang tải: không hạn chót trung vị 40 µs, phân vị 99% khoảng 4 ms; hạn chót 180 µs: 0% slot không được chứng nhận, 28% kết thúc bằng ứng viên đương nhiệm, tốc độ trung bình 6,15 so với 6,93 của quyết định đầy đủ. Tối ưu cắt tỉa theo công suất được thử và bỏ vì làm chậm hơn.
16. E1-6 và E1-9 (30/11/2026, 16:40 UTC, trước khi có kết quả E1-6 nào). Phần chạy chính E1-6 với chứng chỉ phân tầng mất 69 giây mỗi slot (khoảng 19 giờ cho 1.000 slot) và lần chạy ở τ_c = 2,5 ms bị hết bộ nhớ GPU. Chứng chỉ trong E1-6 nay được tính theo bộ nút lồng nhau 25/50/100/400 như bản C (Bổ đề 2): một ô dừng khi với cả hai ε, U ≤ ε hoặc L > ε. Phép kiểm 300 trạng thái: so sánh với ε trùng hoàn toàn với tính trên 400 nút, nhanh hơn 6,4 lần. Giá trị chứng chỉ lưu lại là U của bộ nút cuối cùng đã tính, không nhỏ hơn U trên 400 nút, nên phép kiểm (A6) bằng tổng chứng chỉ chỉ có thể bảo thủ hơn. E1-6 chạy lại từ đầu với cùng hạt giống. E1-9 dừng sau lần lưu ở khối 601 (6×10⁶ màn pha thay vì 10⁸) để nhường GPU, phân tích trên số màn pha này như mục 11. Lỗi mã trong E1-2 (IS): màn pha gần suy biến cho δ² ≤ 0 hoặc NaN, làm hỏng phép chọn mẫu đa thức ở khối 62 của σ_R² = 2,5; δ² được chặn dưới ở 10⁻³⁰⁰ (mode coi như hỏng chắc chắn) và lần chạy tiếp tục từ khối 61 với cùng hạt giống từng khối.
17. Phân tích và bổ sung sau khi các thí nghiệm xong (30/11/2026, 18:00-19:30 UTC). (a) E1-2: ở σ_R² = 1,0, phép kiểm "mọi mẫu IS là một lần mất của ZF" hỏng ở T8R8 với sáu mode bảo vệ tại hai SNR cao nhất (ước lượng dưới 10⁻²⁰⁰, F_Y tràn số dưới); các điểm này bị loại. (b) Phép kiểm nhất quán độ dốc (E1-9 với E1-2) đạt 7/18 trường hợp (T8R8, các cặp của T8R9 và T6R8), không đạt 11/18; trong mọi trường hợp không đạt, κ̂ hoặc κ̂' chưa tới tiệm cận và khoảng kiểm định rỗng vì κ̂' < κ̂. Bài báo cáo đúng là "không đạt", kèm lý do. (c) Phép thử độ chính xác cầu phương trong bài trước đây không truy được nguồn dữ liệu; đã thay bằng phép thử mới có mô tả đầy đủ (`acc_test.py`, 4 màn pha T8R11, tham chiếu là tích phân thích nghi với sai số tương đối 10⁻¹³). (d) E1-6: ràng buộc công suất P̄ = 0,75 không ràng buộc ở mọi chính sách (công suất dùng 0,50 - 0,62), nên V không có tác dụng; bài báo cáo đúng như vậy, không đổi P̄ sau khi xem kết quả. (e) Bộ giám sát (E1-6b) không báo động ở chính sách nào; với 0,002 - 0,15 lần mất mỗi chuỗi, phép kiểm gần như không có lực.
