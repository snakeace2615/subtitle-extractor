"""Local Qwen3 ASR with forced word alignment."""

from pathlib import Path
from typing import Any

from subtitle_extractor.asr.chunked import ChunkedAsrBackend
from subtitle_extractor.asr.quality import RecognitionError
from subtitle_extractor.asr.timestamps import bounds, normalized_text


def aligned_words(text: str, stamps: Any) -> list[dict[str, Any]]:
    # The aligner strips punctuation. Map its tokens back to original transcript spans.
    positions = [i for i, char in enumerate(text) if char.isalnum()]
    chunks = []
    cursor = 0
    start = 0
    previous_start = 0.0
    for stamp in stamps or ():
        token = "".join(c for c in stamp.text if c.isalnum())
        if not token:
            continue
        cursor += len(token)
        stop = positions[cursor] if cursor < len(positions) else len(text)
        span = text[start:stop]
        if normalized_text(span) != token.casefold():
            raise RecognitionError("Qwen3 alignment differs from transcript")
        chunk = {"text": span, "timestamp": (stamp.start_time, stamp.end_time)}
        word_start, _ = bounds(chunk, allow_zero=True)
        if word_start < previous_start:
            raise RecognitionError("Qwen3 word timestamps are not ordered")
        previous_start = word_start
        chunks.append(chunk)
        start = stop
    if text.strip() and (not chunks or cursor != len(positions)):
        raise RecognitionError("Qwen3 word timestamps do not cover the transcript")
    return chunks


class Qwen3AsrBackend(ChunkedAsrBackend):
    name = "qwen3"

    def __init__(self, *, aligner_path: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if self.task != "transcribe":
            raise RuntimeError("Qwen3 ASR supports only task=transcribe")
        self.aligner_path = aligner_path.expanduser().resolve()

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        for path in (self.model_path, self.aligner_path):
            if not path.is_dir():
                raise FileNotFoundError(f"Qwen3 model directory not found: {path}")
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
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
            "attn_implementation": self.attention,
            "local_files_only": True,
        }
        self._pipeline = Qwen3ASRModel.from_pretrained(
            str(self.model_path),
            forced_aligner=str(self.aligner_path),
            forced_aligner_kwargs=options,
            max_inference_batch_size=1,
            max_new_tokens=2048,
            **options,
        )
        return self._pipeline

    def _infer(self, path: Path, language: str, *, sentences: bool = False) -> dict[str, Any]:
        results = self._load_pipeline().transcribe(
            audio=str(path),
            language=None if language == "auto" else language,
            return_time_stamps=True,
        )
        if len(results) != 1:
            raise RecognitionError("Expected one Qwen3 transcription")
        result = results[0]
        return aligned_result(result.text, result.time_stamps, sentences=sentences)


def aligned_result(text: str, stamps: Any, *, sentences: bool) -> dict[str, Any]:
    try:
        chunks = aligned_words(text, stamps)
    except RecognitionError:
        if not sentences:
            raise
        chunks = []
    if sentences and chunks:
        # For a cropped retry, bound the whole utterance by its aligned words.
        chunks = [
            {
                "text": text,
                "timestamp": (chunks[0]["timestamp"][0], chunks[-1]["timestamp"][1]),
            }
        ]
    return {"text": text, "chunks": chunks}
