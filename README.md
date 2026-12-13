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

## 3. Chạy demo TN2 trên máy cá nhân

Yêu cầu: Python 3.10 trở lên, Internet để tải mô hình lần đầu. Chạy từ thư mục gốc repository:

```powershell
cd tn2_lc_reward/demo_tn2
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements-live.txt
.venv\Scripts\python.exe prepare_model.py
.venv\Scripts\python.exe app.py --enable-live --offline --device cpu
```

Mở http://127.0.0.1:7860, chọn **Sinh câu trả lời mới**. Chỉ cần tải mô hình một lần; các lần sau chạy lại lệnh cuối. Dừng bằng Ctrl+C.

Để xem kết quả đã lưu, không cần cài thư viện hay tải mô hình: chạy `python app.py` trong thư mục demo.
