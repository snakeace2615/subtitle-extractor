# Subtitle Extractor

从本地视频或音频中提取带时间轴的原文字幕。这个仓库只负责语音识别，不负责翻译。

默认使用本地 `Granite Speech 5.0 2B` 识别语音，使用 `Qwen3-ForcedAligner-0.6B` 生成词级时间戳。推理使用 Transformers、BF16 和 ROCm GPU。程序启动时递归扫描媒体目录一次，过滤已经成功提取且输入与配置均未变化的视频，处理完后退出。FastAPI 作为可选的单文件调用方式保留。

## 接口边界

输入是本机媒体文件的绝对路径。输出是 subtitle-document/v1 JSON，其中每个片段都有 id、start、end、text。翻译服务直接接受这份 JSON，因此两个服务可分别部署和升级。

## 安装

    python3 -m venv .venv
    source .venv/bin/activate
    # 先安装与你的 ROCm 版本匹配的 PyTorch
    pip install -e '.[asr,dev]'
    cp .env.example .env

安装 ASR 依赖前请先装好与系统匹配的 PyTorch 和 torchaudio。运行前确认 `torch.cuda.is_available()` 为 `True`，并确保系统能够执行 `ffmpeg` 和 `sox`。

安装 [IBM Granite Speech 5.0 2B](https://huggingface.co/ibm-granite/granite-speech-5.0-2b) 和对齐器到本地。已有对齐器时只需下载第一项。启动服务时只读取本地文件。

```bash
hf download ibm-granite/granite-speech-5.0-2b --local-dir ~/models/granite-speech-5.0-2b --include "*.json" "*.txt" "*.jinja" "model.safetensors"
hf download Qwen/Qwen3-ForcedAligner-0.6B --local-dir ~/models/Qwen3-ForcedAligner-0.6B
```

## 使用方法

1. 将视频放入 `/home/simon/modeling-video` 或其任意层级的子目录。默认支持 `.mp4`、`.mkv`、`.mov`、`.webm`、`.m4v` 和 `.avi`。如果视频不含音频流，可在同目录放置同名 `.m4a` 文件（例如 `lesson.mp4` 和 `lesson.m4a`），程序会自动使用该音轨。
2. 在 WSL 中启动项目环境并运行任务：

   ```bash
   cd ~/ai/subtitle-translator/subtitle-extractor
   source .venv/bin/activate
   subtitle-extractor
   ```

   也可以使用 `python -m subtitle_extractor` 或显式执行 `subtitle-extractor scan`。

   程序会先检查媒体目录是否已挂载。默认将 Windows 目录
   `Y:\模型制作视频` 以只读方式挂载到 `/home/simon/modeling-video`。如果当前 WSL
   会话还没有挂载，程序会执行 `sudo mount`，终端可能会要求输入 sudo 密码。
3. 程序递归扫描一次、顺序处理待提取视频，然后自动退出。运行汇总示例：

   ```json
   {
     "status": "complete",
     "discovered": 10,
     "completed": 3,
     "no_speech": 0,
     "skipped": 7,
     "failed": 0,
     "busy": 0,
     "deferred": 0
   }
   ```

原文字幕和状态保存在 `/home/simon/subtitle-output/jobs/<分片>/<job_id>/`：

```text
extract.state.json
source.subtitle.json
```

提取端不会修改视频或向媒体目录写字幕。最终同名中文字幕 SRT 由翻译端生成。重复运行时，文件大小、修改时间和处理配置均未变化的成功任务会自动跳过。

每条视频的处理开始和最终结果会追加写入项目的 `logs/video-results.jsonl`。每条记录都包含视频路径、处理状态、job 目录、输出文件和错误信息；如果处理过程中卡住，文件中的最后一条 `processing` 记录就是当时正在转换的视频。可通过 `SUBTITLE_EXTRACTOR_LOG_DIR` 修改日志目录。

`failed` 大于零时退出码为 1；修复问题后重新运行即可按状态重试。`deferred` 表示文件修改时间不足默认的 60 秒稳定期，等待后重新启动。扫描本身无法启动时退出码为 2。查看详细日志：

```bash
subtitle-extractor --log-level DEBUG
```

## 配置

首次使用可执行 `cp .env.example .env`，再修改 `.env`。常用配置如下：

```env
SUBTITLE_EXTRACTOR_INPUT_DIR=/home/simon/modeling-video
SUBTITLE_EXTRACTOR_INPUT_MOUNT_SOURCE=Y:\模型制作视频
SUBTITLE_EXTRACTOR_INPUT_MOUNT_TYPE=drvfs
SUBTITLE_EXTRACTOR_INPUT_MOUNT_OPTIONS=ro
SUBTITLE_EXTRACTOR_DATA_DIR=/home/simon/subtitle-output
SUBTITLE_EXTRACTOR_BACKEND=granite
SUBTITLE_EXTRACTOR_DTYPE=bfloat16
SUBTITLE_EXTRACTOR_MODEL=/home/simon/models/granite-speech-5.0-2b
SUBTITLE_EXTRACTOR_ALIGNER_MODEL=/home/simon/models/Qwen3-ForcedAligner-0.6B
SUBTITLE_EXTRACTOR_LANGUAGE=english
SUBTITLE_EXTRACTOR_FFMPEG_CHUNK_SECONDS=60
SUBTITLE_EXTRACTOR_FILE_SETTLE_SECONDS=60
```

已有环境升级时，在项目虚拟环境中执行 `python -m pip install -e '.[asr,dev]'`，同步修改本地 `.env` 的后端、模型和精度配置。保留现有对齐器。要切回 Qwen3，将后端、模型和精度分别改回 `qwen3`、`/home/simon/models/Qwen3-ASR-1.7B` 和 `float16`。

Granite 只执行原语种转写，支持英语、法语、德语、西班牙语、葡萄牙语和日语。默认语言为 `english`，也可使用 `auto` 省略输入语种提示。自动模式下结果的 `source_language` 为 `und`。俄语不在支持范围内。对俄语视频请另行选择合适的后端。

Granite 对每个正常音频块只转写一次，直接将带标点的原文交给强制对齐器。对齐或识别异常仍可触发局部重试。提取端不再读取术语表，翻译端独立维护中英文术语映射。

之前未使用识别术语表的 Granite 任务可继续复用缓存。之前启用词表的任务在常规扫描时会重新提取。只处理待办和失败任务可使用 `subtitle-extractor scan --status pending --status failed`。共享目录及 `subtitle-document/v1` 不变。重新提取改变了原文后，翻译端下次扫描会重新翻译对应视频。

如果输入目录不需要挂载，将 `SUBTITLE_EXTRACTOR_INPUT_MOUNT_SOURCE` 留空即可关闭自动挂载。

修改模型、语言、分段方式等输出相关配置后，已有视频会重新提取。仅改变日志级别不会使任务失效。

## 可选 API

    subtitle-extractor api

服务默认监听 http://127.0.0.1:8011，API 文档位于 `/docs`。API 只允许读取 `SUBTITLE_EXTRACTOR_INPUT_DIR` 内的文件。

## 示例

    curl -X POST http://127.0.0.1:8011/v1/transcriptions
      -H 'Content-Type: application/json'
      -d '{"media_path":"/absolute/path/demo.mp4","language":"auto"}'

测试时可设置 `SUBTITLE_EXTRACTOR_BACKEND=mock`，无需加载模型或占用 GPU。

## 全视频人声预检测

只检查一个视频是否有人声，使用相对于输入目录的路径。命令只解码音轨并在 CPU 上运行 Silero VAD，
不会加载识别和对齐模型、调用翻译服务或写入任务目录。

```bash
subtitle-extractor detect-speech "How to Freehand part 1 Circles and Lines.mp4"
```

结果中的 `status` 为 `speech` 或 `no_speech`。时长按解码后的音频计算，区间统计不含 VAD 留白。
`speech_ratio` 是人声时长占比，范围 0 到 1。下面是未检测到人声的示例。

```json
{"status":"no_speech","duration_seconds":1200,"speech_seconds":0,"speech_ratio":0,"speech_regions":0,"rechecked":true}
```

默认 `SUBTITLE_EXTRACTOR_SPEECH_PRECHECK=true`。批处理和 API 使用同一份解码音频预检。
首轮人声少于 3 秒或占比低于 0.5% 时，阈值降至原值的 70%，最短人声时长从 250 毫秒降至 100 毫秒，再检查一次。
合并两轮区间，任一轮检测到人声就继续识别。两轮均未检测到人声时：

- 提取状态文件记录上面的统计字段和 `output: null`，汇总计入 `no_speech`，不消耗失败重试次数。
- 不生成空字幕，不删除历史文件。翻译端按状态跳过，保留已有 SRT。
- 输入和提取配置未改变时，复扫计入 `skipped`。`scan --status no_speech` 仅选择已标记的任务。
- `POST /v1/transcriptions` 返回 HTTP 200 和上面的检测结果。检测到人声时仍返回原有响应和 `subtitle-document/v1`。

背景演唱可能触发检测，微弱讲话也可能漏检。需要单独重试时可用
`SUBTITLE_EXTRACTOR_SPEECH_PRECHECK=false subtitle-extractor extract-one "目录/视频.mp4"`。
`energy` 模式不做全片人声判定。缺少音轨且没有同名 M4A、解码失败或检测错误仍按失败处理。
升级时先更新翻译端以识别新状态。预检测会更改配置指纹，全量扫描可能重跑旧任务。

## 按人声停顿分块

批量扫描、单文件提取和 API 均先用 FFmpeg 解码为 16 kHz 单声道 PCM。
每块从当前位置起，在 45–75 秒内用 Silero VAD 查找无人声间隙，优先选择靠近 60 秒的停顿。
`SUBTITLE_EXTRACTOR_FFMPEG_CHUNK_SECONDS` 是目标秒数，可设为 45–75。旧配置超出范围时请改为 60。
显式选择 `energy` 时按低能量间隙切分，背景音乐可能影响判断。

程序会为片尾预留足够时长。找不到合适停顿时，在可行范围内靠近目标时长切分，仍可能切到连续讲话。
不超过 75 秒的音频整段处理。总长介于 75 和 90 秒之间时无法分成两段至少 45 秒的音频，
此时允许最后一块短于 45 秒。分块不删除静音、不重复音频，按实际采样数累加字幕偏移。
分块策略变更会更新提取配置指纹，已有断点不会混用。

## 词级断句与静音保护

Granite 将每个音频块的原文交给 [Qwen3 强制对齐器](https://github.com/QwenLM/Qwen3-ASR)，按原文恢复标点和空格。对齐缺词或文字不一致时触发局部重试。程序按词级时间戳组句，
默认在标点、至少 0.6 秒停顿、6 秒片段时长或 84 字符上限处断句。
时间仍以原音频为基准，跨音频块累计偏移；不会删除静音后压缩时间轴。
缺失结束时间最多延长 0.6 秒，并限制在下一词开始及音频块结束之前。
相邻单词重叠会收敛到下一词边界；同起点词会合并。
单词超过 3 秒会触发对齐检查，3 秒是检查阈值，不代表发音的硬性时长上限。
若超长词完全落在 VAD 判定的非语音间隔内，以 VAD 为准：舍弃该间隔内的识别文字，
包括同一句中紧随其后的短词，避免删除 `Thank` 后残留 `you`。
记录 `vad_overrode_long_word`，包含原文字和原时间范围，供复核。
此规则只影响出现超长词的非语音间隔；正常时长文字、其他间隔及与人声相交的词不会因此被删除。
若异常范围只覆盖一个较短的 VAD 人声区间，使用该区间（含 VAD 留白）收窄词时间，
记录 `word_timestamp_repaired` 供复核；不会按音量门限裁切文字。
无法可靠修正时，仅重识别异常词及相邻词的局部音频，正常词直接保留。
重试次数沿用 `SUBTITLE_EXTRACTOR_RETRY_LEVELS`，窗口不超过 30 秒及配置的重试窗口上限；
较大的异常范围仍由原有分块重试机制缩小后处理。
局部词级对齐仍失败时，当前后端重新识别该范围，用首尾对齐词限定整段时间。只有原文一致（忽略大小写、空格与标点）、
时间有序且没有越界、并获得启用的 VAD 支持时才接受，记录 `sentence_timestamp_fallback`。
句级回退保留整句，可能超过通常的 6 秒或 84 字符限制，需要人工复核，不猜测词时间来强行拆句。
缺少全部时间戳、倒序时间、过大的词块、回退丢词或重复等仍会失败，不能发布不完整字幕。
相关参数见 `.env.example`。

默认启用 Silero VAD（CPU，模型随 `silero-vad` 包安装，无运行时联网下载），
识别人声区间后与识别输出进行对照。静音检测仅对全零 PCM 直接跳过；
低音量文字会保留并写入质量提示，不再按音量阈值直接删除或裁短时间轴。
VAD 与大部分识别文字冲突、或检测到人声却没有译出原文时，会触发局部重试。
VAD 并非绝对准确，少量冲突会保留供人工复核，不据此压缩原视频时间轴。
需要临时禁用 VAD 时可显式设置 `SUBTITLE_EXTRACTOR_SPEECH_DETECTOR=energy`，
此模式只记录低能量提示，不能识别音乐与讲话的区别。

已有 ROCm 环境升级 VAD 依赖时，可只安装该包，避免替换已安装的 PyTorch：

```bash
python -m pip install --no-deps 'silero-vad>=6.2,<7'
```

[VAD 官方项目](https://github.com/snakers4/silero-vad)。词级对齐可能增加运行耗时。

重复检测同时检查连续相同字幕、单词循环及多词短语循环，并在切分前和跨字幕合并后检查，
避免长循环句被字符上限切开后漏检。短语至少连续重复四次且累计至少 24 个词才触发，
超过 2 秒停顿会重置短语窗口；真实重复强调仍可能触发，因此异常不会被擅自删掉后发布。
缺失结束时间、零时长修正、VAD 修正、局部词级重试和句级回退均写入带时间位置的质量报告。
`word_timestamp_retry` / `word_timestamp_retry_failed` 记录局部对齐尝试，
`retry_windows` 计数仍只表示分块恢复机制创建的子窗口。

## 指定任务、分块恢复与质量报告

只处理一个视频（路径必须相对于媒体根目录，支持空格及 Unicode）：

```bash
subtitle-extractor extract-one "战锤40k涂装教程/银色nmm - Painting Alai NMM Arm.mp4"
```

只处理已经存在且状态符合条件的任务，避免升级配置后全量重新提取：

```bash
subtitle-extractor scan --status pending
subtitle-extractor scan --status failed
subtitle-extractor scan --status pending --status failed
```

筛选命令不会加入未建任务的新视频，也不会因配置变更选中其他状态的任务。
活跃锁、文件稳定期及已完成结果的跳过规则仍有效；质量错误达到重试上限后按下述容错规则处理。
没有筛选参数的 `scan` 继续执行原来的全量扫描。

局部识别质量错误会重试对应音频块：默认最多两级，通常先切到至多 30 秒，
再次异常时切到至多 15 秒（短块会继续减半）。不足 0.25 秒的尾段合并到前一个窗口，
因此最后一个窗口最多增加不足 0.25 秒，音频不会被丢弃。每个重试窗口带最多 1 秒上下文，
按词中点分配互不重叠的所属区间，边缘时间限制在所属区间内，避免重复发布边界词。
GPU、缺少依赖和 I/O 故障不会被当作局部质量问题无限重试。
正常尝试仍严格检查文字与时间戳。`SUBTITLE_EXTRACTOR_MAX_ATTEMPTS`（默认 3）次提取尝试
仍因识别质量失败时，同次运行自动进入容错提取；升级前已达到上限的质量失败任务，下一次运行
直接进入容错流程。更换源文件或提取配置后，严格尝试次数重新计算。

容错模式仍先做正常局部重试，耗尽后对问题区间使用句子级识别，允许新旧文字不一致、疑似重复
和较长字幕。完全没有有效字幕的局部区间会跳过，继续处理后续音频；原来的 VAD 非语音长词处理
保持生效，容错句子识别遇到 VAD 无人声的区间也会跳过。时间戳仍必须有限、有序且限制在对应
音频区间内，无法使用的句子会被舍弃并记录警告。

有可用字幕时发布 `complete`，翻译端可继续工作；`extract.quality.json` 写入
`needs_review: true` 和问题时间范围。请复核 `quality_error_tolerated`、`best_effort_sentence`、
`unusable_sentence_omitted`、`unrecognized_window_omitted` 和 `repetition_retained` 等记录，
输出可能有错词、重复、时间误差或局部缺失。容错不适用于缺音轨、GPU/模型加载、I/O 等运行错误，
也不会发布整部视频都没有字幕的空结果。

任务目录新增两类独立文件，`subtitle-document/v1` 本身不变：

- `extract.chunks/*.json`：已校验音频窗口的原文、诊断信息和校验和。
  复用同时校验媒体来源、提取配置、音频内容和窗口位置；损坏或不匹配的缓存重新识别。
  重跑仍需要 FFmpeg 解码，但已完成窗口不重复调用识别模型。
- `extract.chunks.best-effort/*.json`：容错模式的窗口缓存，与严格模式隔离，避免误用容错结果。
- `extract.quality.json`：低音量冲突、时间估算、局部重试和最终失败位置等。
  `recognized` 表示识别完成但尚未发布；成功发布后写入 `complete` 和源字幕 SHA-256。
  任务最终结果以 `extract.state.json` 为准。失败后旧源字幕保留，不能被下游当作新结果使用。

断点目前保留在任务目录中便于恢复和排查，不自动清理历史配置产生的缓存。
不要在任务运行期间手工修改缓存或状态文件。

## 验证

```bash
pytest
ruff check .
ruff format --check .
```

默认单元测试使用临时 PCM 和模拟 ASR/VAD，不依赖 GPU、网络或真实媒体目录。
新增回归覆盖短语循环、正常间隔重复、轻声识别保留、VAD 冲突、缺失时间戳、
分块中断恢复、缓存失效、重叠边界词归属和状态筛选隔离，以及片头超长词 VAD 修正、
正常词保留、局部重试、句级回退及丢词/越界回退拒绝。
真实录音效果需要单独验收：先用 `extract-one` 处理问题视频，查看质量报告，
抽听音乐、轻声讲话、静音和动态分块边界；确认无循环、漏词或时间漂移后再扩大范围。

本次升级保持 `subtitle-document/v1` 字段及任务目录不变，翻译端继续原样读取。
抓取指纹加入断句版本、静音门控和识别参数，因此旧任务下次批处理将重新提取。
失败时保留旧源字幕文件，状态记为 failed；成功时原子替换源文件，
翻译端根据源文件 SHA-256 自动判断需要重新翻译。
翻译端另提供 SRT 自动换行、分页和带时间点的质量报告，原始 JSON 时间信息保持不变。
