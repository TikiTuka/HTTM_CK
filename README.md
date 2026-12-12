# HTTM 22Nh15

Đề tài: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning

Danh sách thành viên:

1. Võ Quốc Hiếu (github.com/TikiTuka)

2. Nguyễn Nhật Quân (github.com/Nawonn)

## 2. Chạy thực nghiệm LC trên Kaggle

Yêu cầu: tài khoản Kaggle có GPU Tesla T4 và bật Internet để tải mô hình, dữ liệu.

1. Tạo notebook trên Kaggle và tải file `r1_language_consistency_ablation_kaggle_extended.ipynb` lên
2. Bật GPU và Internet trong cài đặt notebook.
3. Chạy cell cài thư viện ở mục 1, sau đó restart kernel.
4. Chạy lần lượt từ mục 2 đến cuối notebook.
5. Chạy cell cuối để tạo tệp ZIP và tải kết quả về máy.

Trong cell cấu hình:

```python
MODE = "full"
```

Chế độ `full` mặc định chạy 600 bước mỗi nhánh, dùng 300 câu hỏi RL qua hai lượt và sinh 2.400 câu trả lời mỗi nhánh. Hai nhánh chạy lần lượt trên một GPU.

Để kiểm tra nhanh, đổi thành `MODE = "smoke"`. Chế độ này chỉ chạy hai bước mỗi nhánh. Sau khi kiểm tra xong, đổi về `full` và chạy lại từ mục 2.

Kết quả nằm trong:

```text
/kaggle/working/r1_lc_ablation_extended/full_<RUN_ID>/
```
