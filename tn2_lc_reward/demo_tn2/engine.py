"""Inference for the existing TN2 checkpoints; no training is performed."""
import hashlib
import json
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bundled_base_model():
    directory = HERE / "models" / "base"
    weights = directory / "model.safetensors"
    if not (directory / "config.json").is_file() or not weights.is_file():
        raise FileNotFoundError("Thiếu mô hình nền trong models/base. Chạy python prepare_model.py hoặc git lfs pull.")
    with weights.open("rb") as stream:
        if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError("models/base mới chứa con trỏ Git LFS. Chạy git lfs pull hoặc python prepare_model.py.")
    return directory


INSTRUCTIONS = {
    "en": "Solve the problem. Write the reasoning entirely in English inside <think>...</think>, followed by the final numeric answer only inside <answer>...</answer>.",
    "zh": "请解答问题。请在<think>...</think>中完全使用中文写出推理过程，然后只在<answer>...</answer>中写出最终数字答案。",
}


def messages_for(question, language):
    if language not in INSTRUCTIONS:
        raise ValueError("Demo TN2 chỉ hỗ trợ tiếng Anh (en) và tiếng Trung (zh).")
    return [{"role": "user", "content": question + "\n\n" + INSTRUCTIONS[language]}]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifacts(run_dir):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8-sig"))
    cold = run_dir / "common_cold_adapter"
    cold_hash = file_hash(cold / "adapter_model.safetensors")
    for arm in ("without_lc", "with_lc"):
        manifest = json.loads((run_dir / arm / "manifest.json").read_text(encoding="utf-8-sig"))
        if manifest["cold_adapter_sha256"] != cold_hash:
            raise ValueError(f"Adapter SFT không khớp manifest của {arm}.")
        if manifest["adapter_sha256"] != file_hash(run_dir / arm / "adapter" / "adapter_model.safetensors"):
            raise ValueError(f"Adapter RL không khớp manifest của {arm}.")
        if manifest["global_step"] != config["config"]["rl_steps"]:
            raise ValueError(f"Checkpoint {arm} chưa đủ số bước trong config.")
    if config["source_sha256"]["reward"] != file_hash(Path(__file__).with_name("lc_reward_utils.py")):
        raise ValueError("Bộ chấm không khớp phiên bản đã dùng trong TN2.")
    return config["config"]


def attach_adapters(base, peft_model_class, run_dir):
    """The RL adapters were trained on base + merged SFT, not the raw base."""
    run_dir = Path(run_dir)
    cold_model = peft_model_class.from_pretrained(
        base, str(run_dir / "common_cold_adapter"), is_trainable=False,
    )
    common = cold_model.merge_and_unload(safe_merge=True)
    model = peft_model_class.from_pretrained(
        common, str(run_dir / "without_lc" / "adapter"),
        adapter_name="without_lc", is_trainable=False,
    )
    model.load_adapter(str(run_dir / "with_lc" / "adapter"), adapter_name="with_lc", is_trainable=False)
    return model


class LiveEngine:
    def __init__(self, run_dir, device="auto", offline=False, base_model=None):
        self.run_dir = Path(run_dir)
        self.cfg = verify_artifacts(self.run_dir)
        self.device_choice = device
        self.offline = offline
        self.base_model = base_model
        self.model = self.tokenizer = None
        self.lock = threading.Lock()

    def load(self):
        if self.model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel
            import lc_reward_utils  # noqa: F401 - verify scorer dependencies before loading weights
        except ImportError as exc:
            raise RuntimeError("Thiếu thư viện suy luận. Xem bước cài requirements-live.txt trong README.") from exc
        device = self.device_choice
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("Không phát hiện CUDA. Dùng --device cpu hoặc cài PyTorch có CUDA.")
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.run_dir / "common_cold_adapter"), local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        source = self.base_model or str(bundled_base_model())
        # Match the experiment's FP32 weights and merge; avoid an unreported quantization change.
        base = AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=torch.float32, attn_implementation="sdpa",
            low_cpu_mem_usage=True, local_files_only=True,
        )
        self.model = attach_adapters(base, PeftModel, self.run_dir)
        self.model.to(self.device)
        self.model.eval()
        self.model.config.use_cache = True

    def compare(self, question, language, answer, seed, max_new_tokens):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Đang sinh câu trả lời cho yêu cầu trước. Vui lòng đợi.")
        try:
            try:
                from lc_reward_utils import language_features, response_features, extract_final_number, strict_format, parse_numeric_answer
            except ImportError as exc:
                raise RuntimeError("Thiếu thư viện bộ chấm. Cài requirements-live.txt theo README.") from exc
            if answer is not None and parse_numeric_answer(answer) is None:
                raise ValueError("Đáp án chuẩn phải là một số, ví dụ 21, 1/2 hoặc 0.5.")
            started = time.perf_counter()
            self.load()
            import torch
            from transformers import set_seed
            prompt = self.tokenizer.apply_chat_template(
                messages_for(question, language), tokenize=False, add_generation_prompt=True,
            )
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            n_prompt = inputs["input_ids"].shape[1]
            if n_prompt > self.cfg["max_prompt_tokens"]:
                raise ValueError(f"Câu hỏi quá dài: {n_prompt} token, giới hạn {self.cfg['max_prompt_tokens']}.")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            result = {}
            for arm in ("without_lc", "with_lc"):
                self.model.set_adapter(arm)
                self.model.eval()
                set_seed(seed)  # reset to the same RNG state for each arm
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                tick = time.perf_counter()
                with torch.inference_mode():
                    output = self.model.generate(
                        **inputs, do_sample=True, temperature=self.cfg["eval_temperature"],
                        top_p=self.cfg["top_p"], max_new_tokens=max_new_tokens,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                generated = output[0, n_prompt:].tolist()
                text = self.tokenizer.decode(generated, skip_special_tokens=True)
                if answer is not None:
                    features = response_features(text, answer, language, independent=True, context=question)
                else:
                    number = extract_final_number(text)
                    features = {"correct": None, "prediction": str(number) if number is not None else None,
                                "format_ok": strict_format(text),
                                **language_features(text, language, independent=True, context=question)}
                result[arm] = {**features, "output": text, "output_tokens": len(generated),
                               "seconds": seconds, "seed": seed,
                               "hit_token_limit": bool(generated and len(generated) >= max_new_tokens
                                                       and generated[-1] != self.tokenizer.eos_token_id)}
            return {"mode": "live", "question": question, "target_lang": language,
                    "answer_number": answer, "seed": seed, "max_new_tokens": max_new_tokens,
                    "temperature": self.cfg["eval_temperature"], "top_p": self.cfg["top_p"],
                    "device": str(self.device), "precision": "float32",
                    "elapsed_seconds": time.perf_counter() - started, **result}
        finally:
            self.lock.release()
