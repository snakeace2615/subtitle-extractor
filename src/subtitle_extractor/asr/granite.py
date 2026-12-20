"""Granite Speech transcription with local Qwen3 forced alignment."""

import wave
from pathlib import Path
from typing import Any

from subtitle_extractor.asr.chunked import ChunkedAsrBackend
from subtitle_extractor.asr.quality import RecognitionError
from subtitle_extractor.asr.qwen3 import aligned_result

LANGUAGES = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "ja": "Japanese",
}


def language_name(language: str) -> str:
    key = language.strip().lower()
    if key == "auto":
        return key
    for code, name in LANGUAGES.items():
        if key in (code, name.lower()):
            return name
    raise ValueError(f"Unsupported Granite Speech language: {language}")


def build_prompt(language: str) -> str:
    prompt = "<|audio|>"
    if language != "auto":
        prompt += f"The speech is in {language}. Transcribe it exactly; do not translate. "
    prompt += "transcribe the speech with proper punctuation and capitalization."
    return prompt


class GraniteAsrBackend(ChunkedAsrBackend):
    name = "granite"

    def __init__(self, *, aligner_path: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if self.task != "transcribe":
            raise RuntimeError("Granite Speech supports only task=transcribe")
        self.aligner_path = aligner_path.expanduser().resolve()

    def _load_pipeline(self) -> tuple[Any, Any, Any]:
        if self._pipeline is not None:
            return self._pipeline
        for path in (self.model_path, self.aligner_path):
            if not path.is_dir():
                raise FileNotFoundError(f"Model directory not found: {path}")
        try:
            import torch
            from qwen_asr import Qwen3ForcedAligner
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Install the asr extra and a compatible PyTorch build") from exc

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("ROCm/CUDA device is not available through torch.cuda")
        dtype = getattr(torch, self.dtype_name, None)
        if not isinstance(dtype, torch.dtype):
            raise TypeError(f"Unsupported torch dtype: {self.dtype_name}")
        options = {
            "dtype": dtype,
            "device_map": self.device,
            "local_files_only": True,
        }
        processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
        # The BLIP-2 projector cannot dispatch to SDPA in Transformers 4.57.
        attention = {"text_config": self.attention, "projector_config": "eager"}
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_path, attn_implementation=attention, **options
        ).eval()
        aligner = Qwen3ForcedAligner.from_pretrained(
            str(self.aligner_path), attn_implementation=self.attention, **options
        )
        self._pipeline = processor, model, aligner
        return self._pipeline

    def _generate_text(self, path: Path, language: str) -> str:
        processor, model, _ = self._load_pipeline()
        import torch

        with wave.open(str(path), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Granite Speech requires 16 kHz mono 16-bit PCM")
            samples = bytearray(audio.readframes(audio.getnframes()))
        waveform = torch.frombuffer(samples, dtype=torch.int16).float().unsqueeze(0) / 32768
        content = build_prompt(language)
        tokenizer = processor.tokenizer
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        with torch.inference_mode():
            inputs = processor(prompt, waveform, return_tensors="pt").to(self.device)
            length = inputs["input_ids"].shape[-1]
            limit = min(2048, model.config.text_config.max_position_embeddings - length)
            if limit <= 0:
                raise ValueError("ASR prompt exceeds Granite Speech context size")
            output = model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=1)
            tokens = output[0, length:]
            if len(tokens) == limit and tokens[-1].item() != model.generation_config.eos_token_id:
                raise RecognitionError("Granite Speech transcription hit the token limit")
            return tokenizer.decode(tokens, skip_special_tokens=True).strip()

    def _infer(self, path: Path, language: str, *, sentences: bool = False) -> dict[str, Any]:
        lang = language_name(language)
        text = self._generate_text(path, lang)
        if not any(char.isalnum() for char in text):
            return {"text": "", "chunks": []}
        _, _, aligner = self._load_pipeline()
        if lang == "auto":
            lang = "Japanese" if any("\u3040" <= ch <= "\u30ff" for ch in text) else "English"
        results = aligner.align(audio=str(path), text=text, language=lang)
        if len(results) != 1:
            raise RecognitionError("Expected one forced alignment")
        return aligned_result(text, results[0], sentences=sentences)
