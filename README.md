# Separate Thinking

## Code structure:

```text
Separate-Thinking/
├── run_benchmark.py        # Chạy benchmark qua command line
├── benchmark_server.ipynb  # Chạy benchmark trên server GPU
├── benchmark_colab.ipynb   # Chạy benchmark trên Colab
├── analyses.ipynb          # Thử một câu, xem xác suất và attention
├── requirements.txt       # Thư viện cần cài
├── README.md
├── src/
│   ├── __init__.py         # API dùng trong notebook
│   ├── models.py           # Load model/tokenizer và xử lý từng họ model
│   ├── thinking.py         # Normal, greedy, soft và separate decoding
│   ├── batching.py         # Tensor batching, padding và KV cache
│   ├── benchmarks.py       # Load dataset, chọn subset, prompt và đọc đáp án
│   ├── checkpoint.py       # Lưu JSON, resume và tổng hợp kết quả
│   ├── metrics.py          # Đếm FLOPs và ghi thông tin môi trường/source
│   ├── runner.py           # ExperimentConfig và chạy benchmark trên một GPU
│   └── multi_gpu.py        # Chia dữ liệu, chạy worker và gộp kết quả nhiều GPU
└── results/                # Kết quả JSON và checkpoint worker
```

## How to run:
1. Clone project và vào thư mục source:

```bash
git clone https://github.com/baohg153/Separate-Thinking.git
cd Separate-Thinking
```

2. Dùng môi trường Python đã có PyTorch >= 2.6 với CUDA tương thích, GPU hỗ trợ
   BF16, rồi cài dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Chạy benchmark, ví dụ:

```bash
python run_benchmark.py --model qwen1.7 --benchmark aime25 --mode separate
```

Ví dụ có tùy chỉnh và lưu candidates:

```bash
python run_benchmark.py --model qwen8 --benchmark math500 --mode separate \
  --k 5 --entropy_t 0.8 --sharp_t 0.7 --batch 2 --seed 42
```

Các cờ đều tùy chọn; giá trị mặc định:

- `--model qwen1.7`: `qwen1.7`, `qwen8`, `qwen32`, `llama8` tương ứng Qwen3-1.7B,
  Qwen3-8B, Qwen3-32B và DeepSeek-R1-Distill-Llama-8B.
- `--benchmark aime25`: `aime24`, `aime25`, `gpqa`, `gsm8k`, `math500`.
  `gpqa` dùng bản public `fingertap/GPQA-Diamond` (test, 198 câu), không cần token. Thứ tự lựa chọn được giữ nguyên.
- `--mode separate`: `greedy`, `normal`, `soft`, `separate`.
- `--reasoning_steps 32768`, `--answer_steps 4096`: giới hạn CoT và answer;
  ngân sách slot/context của pipeline vẫn có thể đóng CoT sớm hơn.
- `--k 5`: tham số top-k của pipeline, dùng cho candidates và lọc sampling.
- `--entropy_t 0.8`: ngưỡng entropy top-k chuẩn hóa trong `[0,1]` để mở nhóm separate.
- `--sharp_t 1`: độ sắc attention trong từng nhóm; phải >0, dưới 1 làm sắc hơn.
- `--batch 1`: số câu trong một tensor batch.
- `--seed`: bỏ qua để sinh seed ngẫu nhiên và lưu seed thực tế vào JSON;
  truyền số nguyên trong `[0, 2**63)` để dùng seed cố định.
- `--save_candidates`: thêm cờ để lưu candidates; bỏ qua là `False`, không cần nhập `True`.

CLI chạy toàn bộ benchmark trên **một GPU**, dùng
`dtype="bfloat16"`, `separate_decision="entropy"`, `fusion=False`.

Mỗi lần chạy tạo JSON mới trong `results/` cạnh `run_benchmark.py`, lưu cấu hình,
seed, kết quả từng câu, accuracy, thời gian và FLOPs. Log từng câu được in khi hoàn thành.
Xem các cờ bằng:

```bash
python run_benchmark.py --help
```