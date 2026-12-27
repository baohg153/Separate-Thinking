# Separate Thinking

## Code structure:

```text
Separate-Thinking/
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

1. Đưa project lên server, mở `benchmark_server.ipynb` bằng kernel Python có
   PyTorch/CUDA tương thích và được cấp GPU.
2. Đặt `PROJECT_ROOT` tới thư mục chứa `src/` và `requirements.txt`.
   Giữ `None` nếu notebook tự tìm đúng project.
3. Chạy cell cài dependencies một lần. Restart kernel sau khi cài, rồi chạy lại
   từ đầu và bỏ qua cell cài đặt. Cell tiếp theo sẽ kiểm tra GPU và package.
4. Chỉnh `ExperimentConfig` và chạy các cell còn lại theo thứ tự.

Các biến trong `ExperimentConfig` cần chỉnh:
- `model`: tên model Hugging Face, ví dụ `Qwen/Qwen3-1.7B`.
- `benchmark`: `gsm8k`, `aime24`, `aime25` hoặc `gpqa`.
- `subset_option`: `"start_end"` chạy `[start, end)`; `"list"` chạy đúng `indices`.
  Index tính từ 0; `end=None` chạy tới hết dataset.
- `mode`: `normal` (sampling CoT), `greedy` (argmax CoT), `soft` hoặc `separate`.
- `answer_decode`: `"sampling"` hoặc `"greedy"`, độc lập với chế độ CoT.
- `batch_size`: số câu trong một batch trên mỗi GPU.
- `num_gpus`: số GPU sử dụng; mỗi GPU giữ một model và xử lý một phần dataset.
- `device`, `dtype`: thường dùng `"cuda"`; precision chọn `auto`, `float16`,
  `bfloat16` hoặc `float32` tùy GPU.
- `max_reasoning_tokens`, `max_answer_tokens`: giới hạn bước CoT và token answer.
- `top_k`, `top_p`: lấy top-k, chuẩn hóa rồi lọc top-p;
  `top_k=None` bỏ giới hạn top-k. `temperature` điều chỉnh phân phối decoding.
- `separate_decision`: `"prob"` mở nhóm khi xác suất top-1
  `<= separate_prob_threshold`; `"entropy"` mở nhóm khi entropy top-k chuẩn hóa
  `>= entropy_threshold` (ngưỡng trong `[0,1]`).
- `sharp_t`: `1` giữ attention gốc; dưới `1` làm attention sắc hơn trong từng nhóm.
- `LOGIN_HF=True`: đăng nhập khi chạy GPQA; chọn tập bằng `gpqa_subset`.
  `local_files_only=True` chỉ dùng model/tokenizer đã tải sẵn.

Trong đó, để tinh chỉnh phương pháp separate thì cần tinh thỉnh parameter: `sharp_t`, `separate_decision`, `separate_prob_threshold`, `entropy_threshold`.

**Giá trị của một số parameter:**
| Parameter | Values |
|---|---|
| `model` | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `amd/ReasonLite-0.6B-Turbo`, `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` |
| `benchmark` | `gsm8k`, `aime24`, `aime25`, `gpqa` |
| `subset_option` | `start_end`, `list` |
| `mode` | `normal`, `greedy`, `soft`, `seperate` |
| `answer_decode` | `sampling`, `greedy` |
| `device` | `auto`, `cuda`, `cpu` |
| `dtype` | `auto`, `float16`, `bfloat16`, `float32` |
| `seperate_decision` | `prob`, `entropy` |

`OUTPUT_DIR` chọn nơi lưu kết quả. Chạy mới: `OUTPUT_PATH=None`, `RESUME=False`.
Chạy tiếp: đặt `OUTPUT_PATH` tới JSON cũ và `RESUME=True`, giữ nguyên cấu hình
và source; nếu dùng nhiều GPU, giữ cả thư mục checkpoint worker.

Mỗi câu hoàn thành được in log và lưu JSON. Cuối lượt chạy có accuracy,
thời gian và thống kê FLOPs.