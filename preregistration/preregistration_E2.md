# Bản chốt thí nghiệm E2 (bài 1)

Lập ngày 01/12/2026. Bản này viết TRƯỚC mọi lần chạy xác nhận của loạt E2. Tại thời điểm viết đã chạy hai việc thuộc phần dựng phương pháp:
- khớp luật nhấp nháy WO trên nửa đầu dữ liệu split-step (shard 0–24);
- hiệu chỉnh bảng PAC.

Chưa chạy bất kỳ phép đánh giá nào của chứng chỉ PAC trên dữ liệu kiểm thử. Mọi thay đổi phương pháp sau thời điểm này được ghi ở mục "Nhật ký sai lệch" và kết quả liên quan được gắn nhãn "khám phá".

## 1. Phương pháp được chốt

**Chứng chỉ trễ dạng PAC.** Theo đặc tả D3 (`scratchpad/fix_spec.md`), cài trong `code/pac.py`:
- Thống kê của cấu hình u: f = min_{n∈R} δ̂²_n trên các cột của tập mode hoạt động.
- Ô: 46 ô theo phân vị của f, với các mốc 0; 10⁻⁴; 3×10⁻⁴; 10⁻³; 3×10⁻³; 0,01; 0,02; 0,03; 0,05; rồi 0,075 đến 0,975 bước 0,025; và 1. Biên ô lấy từ mẫu thử độc lập 2×10⁵ trạng thái (hạt giống 12011 cho GG, 12012 cho WO).
- Ngưỡng của mọi mode trong R tính theo biên dưới của ô. Ô 0 có biên dưới bằng 0 nên không bao giờ được chứng nhận.
- Tỷ số r = min_{n∈R} δ²_n(C_t)/biên dưới.
- 17 mức c: 2,0; 1,5; 1,2; 1,1; 1,0; 0,9; 0,8; 0,7; 0,6; 0,5; 0,4; 0,3; 0,2; 0,1; 0,05; 0,02; 0,01.
- Bảng Ĝ là cận trên Clopper-Pearson một phía ở mức 1 − ζ/N_ô, với ζ = 0,05 và N_ô = 19 tập × 46 ô × 17 mức = 14.858. Bảng được hiệu chỉnh trên 4×10⁶ chuỗi Model B (hạt giống 12021), rồi lấy bao đơn điệu.

**Phần nhấp nháy.** Hậu nghiệm GIG dùng đủ 8 sóng mang. Dùng 16 khoảng con trên ±7 độ lệch chuẩn và các bộ nút lồng nhau 25/50/100/400.

**Luật nhấp nháy.** Mỗi thí nghiệm ghi rõ luật dùng.
- GG: Gamma-Gamma lấy trung bình theo khẩu độ cổng, α = 7,33 và β = 23,58 ở σ_R² = 2,5.
- WO: hiệu chỉnh từ split-step, α = 36,07, β = 560,6, cùng hệ số trung bình η_n từ 0,850 đến 0,927 nhân vào cột của C. Cách khớp: mômen hiệp phương sai, rồi nhân phương sai lên 3,81 lần để đuôi dưới của mô hình trội hơn thực nghiệm ở các mức 10⁻¹ đến 10⁻⁵. Tính trội đã đạt trên nửa dữ liệu giữ lại (`results/wo_law_s2.5.json`).

**Kênh.** Model B như bài, σ_R² = 2,5. Sai số ước lượng tương đối σ_e như E1. Mọi sóng mang đều phát pilot trong mọi slot (giả thiết A5 mới).

## 2. Thí nghiệm và tiêu chí

**E2-1. Kiểm chứng trên split-step, ngoài mẫu.**
- Dữ liệu: shard 25–49 (5×10⁵ lần truyền), không dùng khi khớp luật WO. Cận của mô hình Zernike tính trên 10⁶ màn pha (hạt giống 12101).
- Cấu hình: T8R8, T6R11, T8R11, T6R8, chín tập bảo vệ, bốn độ lệch SNR (0, −5, −10, −15 dB). Chạy cho cả hai luật.
- Tiêu chí A (không điều kiện): ở mọi điểm có ít nhất 30 lần mất, phép kiểm nhị thức một phía của "tần suất ≤ cận" không bác ở mức 5%.
- Tiêu chí C (theo từng lần truyền): z của tổng (mất − chứng chỉ) không vượt 1,645.
- Đạt khi không điểm nào vi phạm. Báo cáo cả hai luật, kể cả khi luật nào đó không đạt.

**E2-2. Số mũ small-ball bằng subset simulation.**
- Thuật toán: bước pCN, p₀ = 0,1, N = 2×10⁴ mỗi mức, R = 10 lần lặp độc lập.
- Phạm vi: sáu cấu hình × bốn tập × (δ, δ'), xuống tới xác suất 10⁻¹².
- κ̂ là độ dốc cục bộ ở dải xác suất nhỏ nhất ước lượng được (10⁻¹² đến 10⁻⁸); SE lấy từ các lần lặp.
- Kiểm nội bộ: trong vùng chồng lấn, khớp với đếm MC trực tiếp của E1-9 trong khoảng 2 SE.
- Làm lại phép kiểm độ dốc đã chốt ở E1-9 với κ̂ mới và độ dốc IS của E1-2: cùng tiêu chí, cùng quy tắc "chưa ổn định".

**E2-3. Bảng PAC.** Chạy cho hai luật và τ_c ∈ {2,5; 10} ms. Không có tiêu chí; đây là bước dựng phương pháp.

**E2-4. Đánh giá chứng chỉ trễ.**
- Thiết lập: hạt giống mới 12401; 4.000 chuỗi × 250 slot; cấu hình, tập, τ, σ_e, ε như E1-4; cả hai luật.
- Phương pháp: PAC (K = 17), PAC-K1 (biên đơn, cùng dữ liệu, dùng để tách đóng góp của phân tầng), cắm thẳng.
- Tiêu chí hợp lệ: phép kiểm một phía của trung bình theo chuỗi của (mất − tổng chứng chỉ) trên slot được chứng nhận không bác ở mức 5%, ở mọi thiết lập có slot được chứng nhận.
- Kiểm có điều kiện, hiệu chỉnh Holm trên toàn bộ nhóm:
  - slot ngay sau một lần mất của cùng cấu hình;
  - 10% ô thấp nhất;
  - X hậu nghiệm dưới phân vị 1%.
  Mỗi nhóm có ít nhất 30 slot được chứng nhận phải không bác "tần suất ≤ chứng chỉ trung bình".
- Đối chứng âm (để đo lực của phép kiểm, không phải tiêu chí đạt):
  - Ĝ chia cho 3, 10 và 30;
  - bảng τ_c = 10 ms dùng cho dữ liệu 2,5 ms.
  Báo cáo k nhỏ nhất mà phép kiểm bắt đầu bác, và mức thiếu hụt nhỏ nhất phát hiện được.

**E2-5. Kiểm chứng kịch bản ở mức trạng thái.**
- Thiết lập: 2.000 trạng thái dừng mới mỗi (τ_c, luật), hạt giống 12501; oracle dùng 10⁵ lần rút tương lai.
- Chỉ số:
  - với mọi cặp (trạng thái, ứng viên) được chứng nhận: số cặp có p-giá trị của "p ≤ chứng chỉ" dưới 0,01;
  - với ứng viên mà bộ cấp phát chọn khi Q ∈ {0, 1, 10, 100} và V = 10: số trạng thái có p-giá trị của "p ≤ ε" dưới 0,01.
- Đường so sánh, tính trên cùng trạng thái:
  - cắm thẳng;
  - conformal hiệu chỉnh trên ứng viên được chọn, dùng 1.000 trạng thái hiệu chỉnh riêng (hạt giống 12502);
  - tốc độ tối đa.
- Tiêu chí: với ứng viên bộ cấp phát chọn, cận trên Clopper-Pearson 95% của xác suất vi phạm phát hiện được phải ≤ 0,5% ở mọi (τ_c, luật, ε, Q). Báo cáo tỷ lệ vi phạm của từng đường so sánh.

**E2-6. Cấp phát.**
- Thiết lập: 500 chuỗi × 1.000 slot, hạt giống 12601.
- Điểm chạy:
  - luật WO: τ_c ∈ {2,5; 10}, độ lệch SNR 0 và −5 dB;
  - luật GG: τ_c ∈ {2,5; 10}, độ lệch 0 dB.
- Chính sách:
  - thuật toán của bài, với V ∈ {1, 10, 100} và P̄ ∈ {0,75; 0,55};
  - cắm thẳng, với P̄ ∈ {0,75; 0,55};
  - dài hạn;
  - conformal theo cặp (định nghĩa cũ);
  - conformal trên ứng viên được chọn.
- Chỉ số: như E1-6, cộng tỷ lệ chuỗi bộ giám sát báo động.
- Kiểm bộ giám sát trên bảng sai: bảng 10 ms dùng ở 2,5 ms, luật GG, 300 chuỗi. Báo cáo tỷ lệ báo động và thời điểm báo động.
- Tiêu chí hợp lệ cho thuật toán của bài: như E2-4, ở mọi điểm chạy.

**E2-7. Thời gian thực.**
- Thiết lập: bộ C mới, 5.000 slot mỗi (τ_c, ε, luật), 1 lõi và 4 lõi, đo thời gian CPU và thời gian thực.
- Đối chiếu bản tham chiếu Python: chỉ cho phép lệch ở ca biên mà chứng chỉ C lớn hơn chứng chỉ Python do làm tròn có hướng. Mọi lệch theo chiều ngược lại tính là lỗi.
- Báo cáo trung vị, phân vị 99%, giá trị lớn nhất, và hệ quả của quy tắc anytime ở hạn chót 180 µs.

**E2-8. Độ bền với mô hình thời gian.** Đây là thí nghiệm khám phá có kế hoạch.
- Mô hình Taylor theo bậc Zernike (ZMODEL = taylor), luật GG.
- Hiệu chỉnh bảng PAC, rồi chạy E2-4 rút gọn (cặp (−1,+1), τ = 1, σ_e = 0,01) và E2-5 với 500 trạng thái.

## 3. Quy tắc phân tích

- Không đổi phương pháp, cỡ mẫu hay tiêu chí sau khi xem kết quả E2.
- Kết quả không đạt được báo cáo đúng như vậy, kèm chẩn đoán.
- Nếu một lần chạy hỏng do lỗi mã: sửa lỗi, chạy lại cùng hạt giống, và ghi vào nhật ký.

## 4. Bổ sung trước khi chạy (01/12/2026)

Phần này được viết sau khi E2-1 đã khởi chạy nhưng chưa có kết quả, và trước mọi lần chạy của các thí nghiệm dưới đây. Mục đích là tăng phạm vi bằng chứng theo phương án rủi ro (`phuong_an_rui_ro_bai1.md`). Phương pháp của chứng chỉ không đổi.

**E2-3b. Bảng PAC cho ε = 10⁻⁴.**
- Cùng thủ tục như E2-3, dùng 4×10⁷ chuỗi, hạt giống 12031.
- Chạy cho τ_c = 10 ms, hai luật.
- Đây là bước dựng phương pháp, không có tiêu chí.

**E2-5b. Kiểm chứng ở mức trạng thái tại ε = 10⁻⁴.**
- Thiết lập: τ_c = 10 ms, hai luật; 500 trạng thái mới (hạt giống 12511); oracle 10⁶ lần rút; bảng E2-3b.
- Tiêu chí như E2-5: với ứng viên bộ cấp phát chọn, cận trên Clopper-Pearson 95% của xác suất vi phạm phát hiện được phải ≤ 1%.
- Báo cáo tỷ lệ vi phạm của từng đường so sánh.

**E2-5c. Điểm vận hành căng.** Chạy E2-5 thêm ở độ lệch SNR −5 dB, cùng hạt giống và cùng tiêu chí.

**E2-9. Kiểm chéo động học trên sóng quang.**
- Dữ liệu: split-step GPU với dịch màn pha theo dòng đông cứng. Vận tốc gió được chọn sao cho hệ số tương quan của Model B tương ứng với τ_c = 10 ms và 2,5 ms. Mỗi τ_c có 2×10⁵ cặp slot (t−1, t), hạt giống 12901.
- Chứng chỉ: dùng bảng E2-3, luật WO.
- Tiêu chí: như E2-4 (trung bình theo khối của mất − chứng chỉ trên slot được chứng nhận, một phía 5%).
- Nếu không đạt: báo cáo đúng như vậy và chạy phương án nâng cấp 2 (mô hình pha cộng biên độ) như một thí nghiệm khám phá có kế hoạch.

**E2-10. Cường độ nhiễu loạn σ_R² = 1,0.**
- Hiệu chỉnh bảng PAC cho σ_R² = 1,0 (luật GG; 4×10⁶ chuỗi; hạt giống 12041).
- Chạy E2-4 rút gọn (cặp (−1,+1), τ = 1, σ_e = 0,01) và E2-5 với 500 trạng thái.
- Tiêu chí như E2-4 và E2-5.

**E2-11. Độ bền.** Mỗi biến thể đánh giá như E2-4 rút gọn.
- Nhiễu tap công suất: sai số tương đối của I_n là η_m ∈ {0,005; 0,01; 0,02}. Chứng chỉ dùng phiên bản có η_m, tức góc hậu nghiệm dịch theo η_m; dữ liệu mô phỏng có nhiễu tương ứng.
- Sai lệch bộ tách mode: thêm ma trận xuyên kênh cố định với hệ số tắt −20 dB vào kênh thật, không có trong mô hình của chứng chỉ.

**E2-12. Subset simulation cho xác suất mất của MMSE.**
- Bước pCN trong không gian (z, copula của X, Y).
- Phạm vi: các cấu hình của E2-2, cặp (−1,+1) và tập lặp (±1,±2), σ_R² = 2,5, luật GG và luật WO; SNR tới mức xác suất 10⁻¹².
- Kiểm nội bộ: khớp với IS (E1-2) và MC (E1-1) ở vùng chồng lấn, trong khoảng 2 SE.
- Kết quả dùng làm độ dốc cho phép kiểm độ dốc của E2-2.

**E2-2b. Số mũ của tập con ba mode.**
- Thêm vào E2-2 bốn tập con ba mode của (±1,±2): (−2,−1,+1), (−2,−1,+2), (−2,+1,+2), (−1,+1,+2).
- Cùng thuật toán và cỡ mẫu như E2-2.
- Mục đích: kiểm hệ quả về mã MDS liên mode, so số mũ của tập con ba mode với số mũ của cặp.

**E2-13. So với các cận mất dữ liệu đồng thời khác.** Biết hình học, σ_R² = 2,5, luật GG.
- Màn pha: 2×10⁵ màn pha mới (hạt giống 12131).
- Cấu hình và tập: như E1-1; độ lệch SNR 0, −5, −10 dB.
- Cách so sánh, trên cùng màn pha:
  - (a) chứng chỉ của bài E_C[B];
  - (b) cận min_n P_n, đúng cho mã lặp, với P_n là cận ZF một mode của chính phương pháp;
  - (c) cận hợp cho mã MDS: tổng theo các tập con k mode của min trên tập con;
  - (d) xấp xỉ độc lập Π P_n (không phải cận).
- Tham chiếu: xác suất mất MMSE của E1-1 (10⁸ mẫu).
- Báo cáo tỷ số với tham chiếu. Ghi rõ ở điểm nào (d) đánh giá thấp mất mát thật.

**E2-14. Độ nhạy khi đặt sai tham số.**
- Dữ liệu: lấy từ mô hình đúng, luật GG, τ_c = 10 ms.
- Biến thể của chứng chỉ:
  - α, β nhân với 0,8 / 1,25 / 0,5 / 2;
  - σ_e của bảng bằng một nửa σ_e thật;
  - bảng của τ_c = 2,5 ms và 10 ms đổi chỗ (đã có trong đối chứng âm).
- Mỗi biến thể đánh giá như E2-4 rút gọn: cặp (−1,+1), τ = 1, 2.000 chuỗi × 250 slot, hạt giống 12141.
- Báo cáo biên an toàn cần thiết, tức tỷ lệ kiểm (mất − chứng chỉ) có ý nghĩa trên các slot được chứng nhận, theo từng mức sai lệch.

## 4b. Bổ sung sau khi có một phần kết quả (01/12/2026, 14:30 UTC)

Lúc viết mục này, đã xem kết quả E2-5 cho ε = 10⁻² và 10⁻³ ở độ lệch 0 dB (cả hai τ_c, cả hai luật) và ở −5 dB với τ_c = 10 ms, cùng E2-11 và E2-2. Phân tích mới trên các dữ liệu này là phân tích thăm dò và sẽ ghi như vậy trong bài. Phân tích trên các lần chạy chưa xem là phân tích xác nhận:
- E2-5 ở −5 dB với τ_c = 2,5 ms;
- E2-5 ở ε = 10⁻⁴;
- E2-5 ở σ_R² = 1,0;
- toàn bộ E2-6.

**E2-15. Độ tin cậy có điều kiện khi kênh xấu.** Dữ liệu: các tệp kết quả oracle của E2-5, không chạy thêm.
- Phân tầng theo quan sát mà bộ phân bổ có trong tay:
  - (i) tổng công suất pilot Σ_n I_n của 8 sóng mang: 10% và 1% trạng thái thấp nhất;
  - (ii) min_n δ̂²_n trên 8 mode tính từ Ĝ: 10% thấp nhất.
- Chỉ số cho mỗi chính sách trong mỗi tầng:
  - tỷ lệ trạng thái vi phạm, dùng cùng phép kiểm như E2-5, kèm khoảng Clopper-Pearson 95%;
  - mức độ vi phạm: trung vị và giá trị lớn nhất của p_oracle/ε trên các trạng thái vi phạm;
  - tần suất mất gộp trong tầng: tổng số lần mất chia tổng số lần gửi.
- Tiêu chí xác nhận cho chứng chỉ, áp cho các lần chạy chưa xem: không trạng thái vi phạm trong mọi tầng; báo cáo cận trên Clopper-Pearson.
- Các đường so sánh chỉ báo cáo mô tả, không đặt tiêu chí.

**E2-16. Mất ngay sau một lần mất.** Dữ liệu: các trường after_loss_* mà e2_alloc đã ghi trong E2-6, không chạy thêm.
- Chỉ số cho mỗi chính sách, gộp trên mọi chuỗi:
  - xác suất mất ở slot t khi slot t − 1 đã mất, bằng tổng after_loss_losses chia tổng after_loss_slots, kèm khoảng Clopper-Pearson 95%;
  - cùng đại lượng, chỉ tính trên các slot được chứng nhận (after_loss_cert_*);
  - tỷ số giữa xác suất này và tần suất mất không điều kiện.
- Tiêu chí xác nhận cho chứng chỉ: trên các slot được chứng nhận ngay sau một lần mất, số lần mất không vượt có ý nghĩa tổng chứng chỉ (cùng phép kiểm một phía như E2-4).

**E2-17. Phân rã độ bảo thủ ở τ_c = 2,5 ms.** Đây là phép chẩn đoán, không có tiêu chí đạt hay không.
- Dữ liệu: 2.000 trạng thái của E2-5 (luật GG và WO, τ_c = 2,5 ms, độ lệch 0 dB), dùng lại hạt giống đã lưu.
- Các biến thể dưới đây đo phần đóng góp của từng nguồn bảo thủ. Từ (b) trở đi không phải chứng chỉ hợp lệ, không bao giờ được trình bày như phương pháp.
  - (a) Chứng chỉ PAC như đã chốt.
  - (b) Ước lượng điểm k/n thay cho cận trên Clopper-Pearson trong mỗi ô.
  - (c) Clopper-Pearson ở mức 1 − ζ, không chia Bonferroni.
  - (d) Ngưỡng tại điểm giữa ô thay cho biên dưới.
  - (e) Lưới mức c mịn gấp đôi.
  - (f) Biết đúng luật có điều kiện của hình học: kỳ vọng của cận ZF có điều kiện (hậu nghiệm GIG) theo phân phối thật của C_t khi biết quan sát. Đại lượng này ước lượng bằng Monte Carlo với cùng bộ sinh mà oracle dùng. Đây là mức sàn mà mọi chứng chỉ dùng thống kê hình học đều không xuống dưới được.
- Báo cáo cho mỗi biến thể:
  - trung vị và phân vị 90% của tỷ số chứng chỉ/p_oracle;
  - tốc độ trung bình của cấu hình chứng nhận được có tốc độ cao nhất ở ε = 10⁻³.
- Mọi cải tiến phương pháp rút ra từ E2-17 phải được chốt thành thí nghiệm mới, với hạt giống mới, trước khi chạy.

## 5. Nhật ký sai lệch

1. E2-12 (01/12/2026, trước khi chạy): bản chốt không ghi hạt giống. Chọn 12121 cho luật GG và 12122 cho luật WO. Thêm tham số dừng p_min = 10⁻¹³ để mọi lần lặp đều ước lượng được tới 10⁻¹²; nếu lần chạy GG đã khởi động trước khi kịp sửa thì giữ nguyên, và các khóa chưa xuống tới 10⁻¹² được báo cáo như vậy.
2. E2-9 (01/12/2026, trước khi chạy): giữ 2×10⁵ cặp mỗi τ_c như bản chốt. Hạt giống tạo cặp là 12901 cho τ_c = 10 ms và 12902 cho 2,5 ms. Hạt giống nhiễu ước lượng là 12911 và 12912. Đánh giá thêm luật GG bên cạnh luật WO đã chốt; kết quả GG chỉ để tham khảo, tiêu chí áp cho luật WO.
3. E2-6 (01/12/2026, trước khi chạy): script mặc định 2.000 chuỗi. Các dòng lệnh trong hàng đợi đặt rõ 500 chuỗi như bản chốt, và sửa lỗi này trước khi bất kỳ lần chạy nào bắt đầu.
4. E2-6 (01/12/2026, lỗi kỹ thuật): hai lần chạy giai đoạn "run" của luật WO, độ lệch 0 dB (τ_c = 10 ms và 2,5 ms), dừng do hết bộ nhớ GPU ở bước tự kiểm tra lúc 13:20 và 13:24 UTC, trước khi đánh giá slot nào. Nguyên nhân: ngưỡng bộ nhớ trống của hàng đợi được hạ xuống 2.300 MiB để chạy song song nhiều job hơn. Giai đoạn hiệu chỉnh của hai lần chạy này đã xong và được giữ nguyên. Giai đoạn "run" được chạy lại với đúng lệnh và hạt giống cũ; ngưỡng hàng đợi nâng lên 5.000 MiB. Log lỗi giữ lại với hậu tố _oom1. Phương pháp và tiêu chí không đổi.
5. E2-16 (01/12/2026, trước khi xem bất kỳ kết quả E2-6 nào): e2_alloc chỉ cộng dồn tổng chứng chỉ trên mọi slot được chấp nhận, không tách riêng các slot ngay sau một lần mất. Vì vậy không tính đúng được thống kê đã chốt (số lần mất so với tổng chứng chỉ trên các slot được chứng nhận ngay sau một lần mất). Thay thế như sau:
   - Phép kiểm chính: cùng phép kiểm một phía theo chuỗi như E2-4, nhưng thay tổng chứng chỉ bằng ε nhân số slot. Đây là kiểm trực tiếp lời hứa "xác suất mất ≤ ε ở từng slot" trên các slot được chứng nhận ngay sau một lần mất.
   - Phép kiểm phụ: dùng chứng chỉ trung bình của mỗi chuỗi trên các slot được chấp nhận làm đại diện cho tổng chứng chỉ.
   - Nhóm có dưới 30 slot được chứng nhận ngay sau một lần mất được đánh dấu là thiếu cỡ mẫu.
   Các chỉ số mô tả khác của E2-16 giữ nguyên.
6. E2-11 (02/12/2026, trước khi chạy lại): khi soạn định lý về tap công suất có nhiễu, nhóm thấy rằng lần chạy E2-11 với nhiễu tap (0,5%, 1%, 2%) đưa công suất đo thẳng vào hậu nghiệm và vào các góc bảo vệ, không trừ biên sai số. Cách làm đó chỉ hợp lệ khi sai số chung cho mọi sóng mang, trong khi thí nghiệm mô phỏng sai số độc lập theo từng sóng mang. Vì vậy chứng chỉ đã đánh giá không phải chứng chỉ mà định lý bảo đảm. Bổ sung thí nghiệm E2-11b:
   - Chứng chỉ: cài đúng theo định lý tap công suất có nhiễu (bản nháp F_theory.tex, khối F4), với hộp sai số suy từ mô hình nhiễu của E2-11: sai số riêng từng sóng mang, hệ số Υ = (1 + η)/(1 − η), không có sai số chung. Hậu nghiệm và góc bảo vệ tính đúng như định lý quy định.
   - Cấu hình: giống hệt E2-11, gồm bản rút gọn, τ_c = 10 ms, η ∈ {0,005; 0,01; 0,02}, cùng hạt giống để so cặp với lần chạy cũ.
   - Tiêu chí: như E2-11, không nhóm nào có số lần mất vượt có ý nghĩa tổng chứng chỉ trên các slot được chứng nhận.
   - Báo cáo thêm: tỷ lệ slot được chứng nhận so với lần chạy không hiệu chỉnh, tức giá của việc bảo vệ trước nhiễu tap.
   Kết quả E2-11 cũ được giữ trong bài như phép kiểm độ bền của chứng chỉ khi không biết có nhiễu, và ghi rõ là định lý không bao phủ trường hợp đó.
7. E2-11b và E2-11c (02/12/2026, 18:15 UTC, trước khi xem bất kỳ kết quả E2-11b nào): phản biện nội bộ chỉ ra rằng trong máy thu thật, thống kê hình học f tính từ Ĝ chia cho công suất đo. Khi tap công suất có nhiễu, f cũng nhiễu theo, nên bảng được đọc sai ô. Định lý tap nhiễu chỉ đúng khi thống kê hình học không phụ thuộc thang cột.
   - Mô phỏng tính f thẳng từ Ĉ nên không lộ lỗi này. E2-11b (đang chạy) vì vậy chỉ kiểm phần hậu nghiệm và góc bảo vệ của định lý, với thống kê hình học lý tưởng. Kết quả E2-11b sẽ được báo cáo đúng với ý nghĩa đó.
   - Bổ sung E2-11c để kiểm toàn bộ định lý đã sửa. Thống kê hình học là f̃ = min_{n∈R} δ²_n(Ĝ)/‖ĝ_n‖², không phụ thuộc thang cột nên không cần công suất. Bảng PAC cho f̃ hiệu chỉnh đúng như bảng pac_gg_tc10 (cùng hạt giống, cỡ, cách lấy biên ô, mức c và ζ); chỉ thống kê thay đổi.
   - Cấu hình E2-11c giống hệt E2-11b, gồm bản rút gọn, τ_c = 10 ms, luật GG, η ∈ {0; 0,005; 0,01; 0,02} và cùng hạt giống. Mức η = 0 được thêm để đo giá riêng của việc đổi thống kê.
   - Tiêu chí như E2-11. Báo cáo thêm tỷ lệ slot được chứng nhận so với E2-11 và E2-11b.
8. Đường so sánh bổ sung và biến thể sai số chung (02/12/2026, 18:15 UTC, trước khi các lần chạy oracle ε = 10⁻⁴ và −5 dB với τ_c = 2,5 ms kết thúc):
   - **B1. Conformal phân tầng (Mondrian).** Hiệu chỉnh ngưỡng conformal riêng trong từng tầng quan sát được, dùng các trạng thái hiệu chỉnh đã lưu trong tệp oracle (cal_plug, cal_losses). Tầng là 10 nhóm theo thập phân vị của ước lượng plug-in của cấu hình, chia chéo với 5 nhóm theo ngũ phân vị của Σ_n I_n. Quy tắc chọn giống conformal hiện có: cấu hình tốc độ cao nhất có rủi ro hiệu chỉnh ≤ ε.
   - **B2. Ước lượng dự báo Monte Carlo.** Xác suất mất dự báo của mỗi cấu hình là tần suất mất trên các phần tiếp diễn của trạng thái hiệu chỉnh gần nhất theo quan sát. Láng giềng gần nhất tính theo (log Σ_n I_n, log f, log plug-in), dùng 50 láng giềng; chọn cấu hình tốc độ cao nhất có ước lượng ≤ ε.
   - B1 và B2 được đánh giá offline trên các tệp oracle E2-5, không chạy GPU thêm. Chỉ số giống các đường so sánh khác: số trạng thái vi phạm theo phép kiểm E2-5, tốc độ, và các tầng của E2-15. Với các tệp đã xem (mục 4b), kết quả B1 và B2 là thăm dò; với các tệp chưa xem, kết quả là mô tả có chốt trước. Đường so sánh không có tiêu chí đạt.
   - **E2-11c, biến thể sai số chung.** Thêm một lần chạy có sai số khuếch đại chung cho mọi sóng mang, phân bố đều trong ±2% và độc lập với kênh, cộng với sai số riêng η = 0,01. Chứng chỉ dùng Υ_c tương ứng theo định lý đã sửa.
9. E2-11d (02/12/2026, trước khi chạy): E2-11c dùng thống kê f̃ không phụ thuộc thang cột. Thống kê này hợp lệ nhưng làm mất thông tin chuẩn cột, nên chạy thử chỉ chứng nhận khoảng 0% số slot. E2-11c vẫn chạy như đã chốt, và kết quả được báo cáo như cái giá của cách sửa đó. Bổ sung E2-11d: chứng chỉ dùng thống kê tính từ công suất đo, kèm bảng bền vững theo hộp sai số (Theorem R). Bảng chứa tỷ số cửa sổ mở rộng/thu hẹp, Clopper–Pearson lấy cực đại trên J hộp con của hệ số khuếch đại chung. Định lý đúng với mọi luật nhiễu nằm trong hộp.
   - Văn bản chốt đầy đủ bằng tiếng Anh nằm ở mục 7 của tệp nháp noisytap_v2.md (lưu kèm bản chốt). Văn bản đó là phần ràng buộc. Tóm tắt:
     - Bảng: dùng 4×10⁶ chuỗi và các biên ô của pac_gg_tc10. Chính là 12 ô, phụ là 7 ô. J = 4 khi có sai số chung, J = 1 khi không có. Kèm bảng tham chiếu cùng số ô với công suất đúng.
     - Các lần chạy: bản rút gọn, 4000 chuỗi × 250 slot, hạt giống 12401. Gồm η ∈ {0,005; 0,01; 0,02}; η = 0,01 với sai số chung ±2%; cùng cấu hình đó ở SNR bị ép; một nhánh 7 ô; và các nhánh tham chiếu công suất đúng.
     - Tiêu chí chính: phép kiểm một phía E2-4 trên các slot được chứng nhận không bị bác ở mức 5% trong mọi nhánh; các phép kiểm Poisson theo ô độ tin cậy (Holm) đạt; không mẫu nào nằm ngoài hộp sai số.
     - Phụ (mô tả): chênh lệch tỷ lệ chứng nhận so với bảng công suất đúng cùng số ô, so với bảng 46 ô của bài, và so với f̃.
     - Không thay đổi gì sau khi xem kết quả.

10. Các mục sai lệch (đánh số 10–18 trong bản tổng hợp) phát hiện khi lập bản tổng hợp kết quả (02/12/2026). Văn bản gốc tiếng Anh, giữ nguyên để khớp với tệp kết quả:
   - **D1 (10). E2-5, E2-5b/c, E2-10 conformal calibration size.** The protocol fixes 1,000 calibration states (seed 12502) for the conformal baseline; every e2_oracle run used the script default of 2,000 calibration states (`--conformal_calib 2000`, seed 12502; E2-10 seed 12522) with 2x10^4 draws each (E2-5b: seed 12512, not in the protocol either). Noticed on 2026-12-02 while building the digest, after all E2-5 results were seen. The baseline has no pass criterion; its results are reported with the size actually used. No rerun.
   - **D2 (11). E2-8 settings not fixed in the protocol.** Run on 2026-12-02 with: reduced E2-4 at the E2-4 seed 12401, 4000 chains x 250 slots (E2-4 defaults); E2-5 with 500 states, seeds 12531 (states) and 12532 (conformal calibration, 2,000 states x 2x10^4 draws, as E2-10), n_f = 10^5; both tau_c (the Taylor tables exist for 10 and 2.5 ms); GG law; ZMODEL=taylor for tables, data and oracle. The launch command of the Taylor tables `pac_gg_taylor_tc{10,2.5}` (seed 12051, 4x10^6 chains, edges pac_edges_gg) was not logged; their provenance is checked by recalibrating pac_gg_taylor_tc10 under ZMODEL=taylor with the same seed (`e2_8_pac_taylor_tc10_repro`): pending (job running; result line appended to `results/e2/e2_8_pac_taylor_tc10_repro.log`).
   - **D3 (12). E2-10 reduced E2-4 run late.** The reduced E2-4 of E2-10 (sigma_R^2 = 1.0) had not been run; it was run on 2026-12-02 (seed 12401, 4000 x 250, both tau_c, tables pac_gg_s1.0_tc{10,2.5}), after the E2-10 oracle results (seeds 12521/12522, not recorded in the protocol) had been seen. Method and criterion unchanged. Also record: with 500 states the E2-5 criterion (CP95 upper limit <= 0.5%) cannot be met even with zero violations (the minimum is 1 - 0.05^(1/500) = 0.597%); the E2-10 oracle runs had 0/500 violating states at every eps and Q, CP95 0.597%, and are reported as failing the criterion as written for this reason (E2-5b avoided the problem with a 1% limit).
   - **D4 (13). E2-9 summary defect.** In `e2_ff_wo_tc10` 24 of the 800,000 certificates are NaN; they are not certified (NaN <= eps is false), so decisions and losses are unaffected, but e2_ff.py sums B x 1{certified} and the pooled sum and block test became NaN / -inf. The test was recomputed from the saved per-pair arrays with the NaN excluded (`results/e2/digest/e2_9_recheck.json`): 0 losses on certified slots, t = -414 (eps 1e-2) and -866 (eps 1e-3). The other three E2-9 runs have no NaN and the recomputation reproduces their stored values exactly. No rerun.
   - **D5 (14). E2-14 implementation (before any E2-14 run).** (a) e2_delay.py gained `--cert_alpha_scale`, `--cert_beta_scale` (certificate uses (a alpha, b beta) in Tables, ObsTables and the GIG posterior; data keep the true law; subgroups defined with the true law) and `--table_se_scale` (table read at s sigma_e); pac.py gained `--sig_e`. Defaults are bitwise unchanged: old and new code give bitwise identical npz files for an e2_delay reduced run with --pac_mismatch (163 arrays), pac.py edges (57) and pac.py calib (572) (`~/jsac_paper1/scratch_e214/bitwise.txt`). (b) "alpha, beta multiplied by 0.8 / 1.25 / 0.5 / 2" is run as both scaled together (primary reading) and, as a supplement, alpha alone and beta alone. (c) The table with half the true sigma_e needs a new calibration: pac.py --sig_e 0.005 with the procedure and seeds of pac_gg_tc10 (pilot seed 12011, 2x10^5; calibration seed 12021, 4x10^6 chains); evaluated with --table_se_scale 0.5 on data with sigma_e = 0.01. (d) Swapped tables: the 2.5-ms table on the 10-ms data, as pac_mismatch in the same run as the correctly specified reference (`e2_14_base_swap`); the opposite direction is the E2-4 negative control. All runs: reduced, 2000 chains x 250 slots, seed 12141, GG, tau_c = 10 ms.
   - **D6 (15). E2-7 execution.** The 8 exports (5,000 slots, seed 12701) were run on 2026-12-02 from the cached outward tables of 2026-12-01; the export helper wrote them to directories named `*_ee2/*_ee3` (tag bug in e2_7_server.sh), renamed to `*_e2/*_e3` before the timing runs (no content change). Timing ran only after all other jobs of ours had ended and the 1-min load average was below 3.5; the remaining load came from other users' services (logged in `results/e2/e2_7/chain.log`).
   - **D7 (16). E2-11d reliability bins.** The run files store reliability counts on half-decade bins (edges 10^(k/2)); the preregistered bins [0, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1] were approximated by merging into [0, 1e-3, 1e-2, 10^-1.5, 0.1, 10^-0.5, 1]. Holm over 96 bin tests (8 arms): 0 rejections; on the 148 unmerged bins also 0.
   - **D8 (17). E2-12, WO internal check.** E1-1 and E1-2 exist only for the GG law, so the internal check of E2-12 is not applicable to the WO run; the WO slopes are reported without it.
   - **D9 (18). E2-16 timing of the analysis.** run_condrel_pending.sh ran at 2026-12-01 20:16 UTC while five of the seven E2-6 runs were unfinished (it skipped them); e2_afterloss.py was run on those five on 2026-12-02 01:23 UTC with the same code and label (`e2_afterloss_confirmatory_20261202T012352Z_rest.log`). The E2-15 part was not rerun (its outputs exist).
11. E2-12d, chạy sâu (mục 19) (02/12/2026, trước khi chạy): độ dốc mất mát MMSE của mã lặp 4 mode (GG, T8R11) tăng tới đỉnh 2,85 quanh 10⁻¹² rồi giảm (2,76 ± 0,14 ở 4×10⁻¹⁴). Luật WO cùng cấu hình đi trọn đường: lên 2,89 rồi về 2,00. Bổ sung một lần chạy sâu để kiểm dự đoán bậc ½·min{α, κ⋆} = 2,0.
   - Lệnh: subset_loss.py, cấu hình T8R11, hai tập "Q rep" và (−1,+1), N = 50000, R = 20, p_min = 10⁻¹⁸, hạt giống 12123, luật GG.
   - Ước lượng: độ dốc của đường trung bình, sai số chuẩn jackknife theo lần lặp. Từ nay đây là ước lượng chính cho mọi độ dốc E2-12, thay cho trung bình các độ dốc theo từng lần lặp; cả hai đều được báo cáo.
   - Tiêu chí: độ dốc cục bộ ở xác suất thấp nhất đạt được nằm trong 2,0 ± 2 sai số chuẩn, hoặc giảm đơn điệu về phía 2,0 trên ba mức cuối. Nếu không, báo cáo là luật phân tập chưa được xác nhận cho trường hợp này.
12. E2-4n, kiểm quy tắc NACK (02/12/2026, trước khi chạy): ô E2-4 không đạt là GG, τ_c = 2,5 ms, cặp T6R11, độ trễ τ = 5, ε = 10⁻², nhóm slot ngay sau một lần mất. Quy tắc được kiểm: phản hồi NACK của slot t − 1 có ở đầu slot t. Kể từ một lần mất, bộ phân bổ dùng cấu hình dự phòng cho mọi slot mà quan sát dùng để chứng nhận còn cũ hơn lần mất đó, tức τ − 1 slot.
   - Cấu hình: như ô đó của E2-4 (4000 chuỗi × 250 slot), chạy hai hạt giống: 12401 để so cặp với lần chạy cũ, và 12461 là hạt giống mới.
   - Tiêu chí: phép kiểm một phía của E2-4 không bị bác ở mức 5% trên hai nhóm: (a) mọi slot được chứng nhận; (b) các slot được chứng nhận trong τ slot đầu tiên sau khi kết thúc giai đoạn dự phòng.
   - Báo cáo thêm tỷ lệ slot ở chế độ dự phòng (giá của quy tắc).
13. E2-5d, thêm trạng thái oracle (02/12/2026, trước khi chạy): với 2000 trạng thái và 0 vi phạm, cận trên Clopper–Pearson 95% của tỷ lệ trạng thái vi phạm là 1,5×10⁻³, lớn hơn ε = 10⁻³.
   - Cấu hình: chạy thêm 3000 trạng thái cho mỗi luật GG và WO, ở τ_c = 10 ms, độ lệch 0 dB, cùng bảng PAC và cùng thủ tục như E2-5. Hạt giống trạng thái mới là 12541–12544 (GG) và 12545–12548 (WO), chia bốn tiến trình 750 trạng thái. Hạt giống hiệu chỉnh 12502.
   - Gộp với 2000 trạng thái cũ thành 5000 trạng thái mỗi luật.
   - Tiêu chí: cận trên Clopper–Pearson 95% một phía của tỷ lệ trạng thái vi phạm của chính sách "ours" (Q = 1) ở ε = 10⁻³ không vượt 10⁻³. Nếu có vi phạm, báo cáo đúng con số.
14. E2-17b, giá của việc kẹp hậu nghiệm (02/12/2026, trước khi chạy): trên 2000 trạng thái E2-5 (GG, τ_c = 10 và 2,5 ms, 0 dB), so chứng chỉ dùng ô hậu nghiệm và góc bảo vệ (như triển khai) với chứng chỉ tính tích phân hậu nghiệm GIG chính xác bằng cầu phương độ phân giải cao, cùng bảng hình học. Báo cáo trung vị và phân vị 90% của tỷ số, cùng thay đổi tốc độ được chứng nhận ở ε = 10⁻³. Đây là thí nghiệm mô tả, không có tiêu chí đạt.
15. Ghi chú khi chạy các mục 12–14 (02/12/2026):
   - E2-4n chạy đủ ba mức σ_e, vì ô không đạt ban đầu gồm cả ba. "Một lần mất" hiểu như nhóm sau-mất của E2-4, tức mất của cấu hình được đánh giá ở bất kỳ slot nào. Phép kiểm chính cho nhóm (b) là phép kiểm theo chuỗi, phép kiểm nhị thức là phụ. Không hiệu chỉnh Holm, như vậy là chặt hơn.
   - E2-5d: lệnh chạy gốc của hai tệp e2_oracle_gg_tc10 và e2_oracle_wo_tc10 không có trong gpu_queue.log. Lệnh được dựng lại từ thiết lập đã lưu trong tệp kết quả, và các phép kiểm khi gộp xác nhận thiết lập trùng khớp.
   - E2-5d phát hiện một cặp (trạng thái, cấu hình) có xác suất mất vượt chứng chỉ có ý nghĩa: WO, tệp s12547, trạng thái 683, ứng viên 0; chứng chỉ 1,55×10⁻³, 269 lần mất trên 10⁵ lần rút. Kết quả này được báo cáo trong bài. Nó không vi phạm tiêu chí của mục 13, và không mâu thuẫn với định lý, vì bảo đảm có điều kiện theo quan sát chứ không theo trạng thái đúng.
   - E2-17b: chỉ phần hậu nghiệm được tính chính xác; phần tính bên trong dùng chung cho cả hai phiên bản.
16. Bổ sung sau phản biện ngoài (02/12/2026, trước khi chạy). Mọi tệp oracle đã được xem, nên các phân tích offline dưới đây được ghi là thăm dò; riêng mục (b) và (c) dùng dữ liệu mới.
   - (a) B3, plug-in cộng biên cố định: cấu hình được chọn nếu plug-in nhân với hệ số m vẫn ≤ ε. Hệ số m nhỏ nhất (trên lưới 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) sao cho không trạng thái hiệu chỉnh nào vi phạm (theo cal_plug, cal_losses). Đánh giá offline trên mọi tệp oracle E2-5, cùng chỉ số với các đường so sánh khác. Không có tiêu chí đạt.
   - (b) E2-14b, bảng dựng ở nhiễu loạn nhẹ đem dùng cho nhiễu loạn mạnh: bảng σ_R² = 1,0 (pac_gg_s1.0_tc10, pac_gg_s1.0_tc2.5) dùng trên dữ liệu σ_R² = 2,5. Cấu hình: E2-4 rút gọn, luật GG, τ_c = 10 và 2,5 ms, 4000 chuỗi × 250 slot, hạt giống 12471. Tiêu chí: phép kiểm một phía của E2-4 trên các slot được chứng nhận; nếu bị bác, báo cáo là bảng không chuyển được sang điều kiện khắc nghiệt hơn. Báo cáo thêm tỷ lệ chứng nhận.
   - (c) E2-1b, hội tụ của split-step: chạy lại bộ mô phỏng sóng quang với lưới mịn gấp đôi và gấp đôi số màn pha, σ_R² = 2,5, 2×10⁴ lần, hạt giống 12481. So chỉ số nhấp nháy của công suất từng cổng và từng mode, và các thống kê ghép mode, với lưới gốc. Tiêu chí: mọi thống kê thay đổi dưới 10% tương đối; nếu không, báo cáo là bộ mô phỏng chưa hội tụ.
   - (d) Phân tích ở SNR hữu hạn γ₀ = 60 dB, từ dữ liệu E2-12 có sẵn: độ dốc cục bộ và xác suất mất của các cấu hình T8R8, T8R9, T8R10, T8R11 tại 60 dB. Mô tả, không có tiêu chí.
17. Bảng thiết kế từ dữ liệu E2-12 (07/12/2026, trước khi tính). Mọi tệp E2-12 đã được xem, nên đây là phân tích thăm dò, chỉ mô tả, không có tiêu chí đạt.
   - Nguồn: e2_12_wo_summary.json và e2_12_gg_summary.json, trường snr_dB_at_P. Không chạy mô phỏng mới.
   - Nội dung: với M = 8 và N_r = 8, 9, 10, 11, cho cặp (−1, +1) và lặp trên bốn mode, báo cáo SNR cần để xác suất mất chung MMSE đạt 10⁻⁴, 10⁻⁶ và 10⁻⁸. Báo cáo thêm số dB cho mỗi bậc thập phân, bằng hồi quy bình phương tối thiểu của SNR theo −log₁₀ P trên các điểm 10⁻⁸, 10⁻¹⁰ và 10⁻¹². Đặt cạnh giá trị 10/d của luật, với d = (N_r − M + 1)/2.
   - Luật WO là luật chính, trình bày trong bài. Luật GG đưa vào tài liệu bổ sung.
18. Ghi chú phân tích mục 16(c) (07/12/2026, sau khi chạy). Con số "tối đa 3,3%" trong bản thảo trước không truy được nguồn. Phép so sánh được tính lại từ các tệp ss_conv/{orig, gridonly, ns20only, fine2x, fine2x_wide}. Định nghĩa dùng: chỉ số nhấp nháy của 9 công suất khẩu độ; trung bình các phần tử ma trận ghép có trung bình trên 10⁻³; chỉ số nhấp nháy của chính các phần tử đó. Ngưỡng 10⁻³ được chọn sau khi thấy dữ liệu, vì các phần tử nhỏ hơn bị nhiễu lấy mẫu.
   - Cấu hình đăng ký (fine2x): tối đa 3,1%, 4,1% và 5,5%. Đạt tiêu chí 10%.
   - Cửa sổ rộng gấp đôi (fine2x_wide, thăm dò): chỉ số nhấp nháy của công suất khẩu độ đổi tới 15,5%. Kết quả này được báo cáo trong tài liệu bổ sung.
