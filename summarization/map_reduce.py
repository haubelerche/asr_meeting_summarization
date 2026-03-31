"""
Stage 4: Map-Reduce Summarization using LLM (OpenAI or Gemini).

For long meetings (1-3 hours), the transcript is too large for a single LLM call.
Strategy:
  1. MAP: Split transcript into ~15min chunks → summarize each chunk independently.
  2. REDUCE: Combine all chunk summaries → generate final meeting minutes.
"""

import logging
import time

import config
from utils.alignment import AlignedSegment, format_timestamp

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Prompt Templates
# ──────────────────────────────────────────────

MAP_PROMPT = """Bạn là một trợ lý AI chuyên phân tích cuộc họp tiếng Việt.

Dưới đây là một phần transcript của cuộc họp (phần {part_num}/{total_parts}, từ {start_time} đến {end_time}):

---
{transcript_chunk}
---

Hãy trích xuất thông tin quan trọng từ phần này:

1. **Ý chính** (các điểm chính được thảo luận)
2. **Quyết định** (nếu có quyết định nào được đưa ra)
3. **Action Items** (nhiệm vụ cần thực hiện, gán cho ai nếu biết)
4. **Thông tin quan trọng** (số liệu, deadline, tên riêng đáng chú ý)

Viết ngắn gọn, rõ ràng, giữ nguyên thuật ngữ chuyên ngành. Phản hồi bằng tiếng Việt."""

REDUCE_PROMPT = """Bạn là một trợ lý AI chuyên viết biên bản cuộc họp bằng tiếng Việt.

Dưới đây là bản tóm tắt của {total_parts} phần trong một cuộc họp dài:

---
{all_summaries}
---

Hãy tổng hợp tất cả các phần trên thành MỘT biên bản cuộc họp hoàn chỉnh theo format Markdown sau:

# BIÊN BẢN CUỘC HỌP

## Thông tin chung
| Thông tin | Chi tiết |
|---|---|
| **Thời lượng** | {duration} |
| **Số người tham gia** | {num_speakers} |

## Tóm tắt tổng quan
(2-3 câu tóm tắt mục đích và kết quả chính của cuộc họp)

## Nội dung chi tiết
(Các nội dung chính được thảo luận, sắp xếp theo chủ đề/thời gian)

## Quyết định đã đưa ra
(Liệt kê các quyết định quan trọng)

## Action Items
| STT | Nhiệm vụ | Người phụ trách | Ghi chú |
|---|---|---|---|

## Kết luận
(Kết luận chung của cuộc họp)

---

Yêu cầu:
- Viết chuyên nghiệp, rõ ràng, bằng tiếng Việt.
- Giữ nguyên thuật ngữ chuyên ngành, tên riêng.
- Không bịa thêm thông tin không có trong transcript.
- Nếu thông tin không rõ ràng, đánh dấu [?]."""


# ──────────────────────────────────────────────
# LLM Backend Abstraction
# ──────────────────────────────────────────────

def _init_llm():
    """Initialize LLM client based on config.LLM_BACKEND."""
    backend = config.LLM_BACKEND.lower()

    if backend == "openai":
        from openai import OpenAI
        if not config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required. Set it in .env")
        client = OpenAI(api_key=config.OPENAI_API_KEY)
        logger.info(f"LLM backend: OpenAI ({config.OPENAI_MODEL})")
        return ("openai", client)

    elif backend == "gemini":
        import google.generativeai as genai
        if not config.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is required. Set it in .env")
        genai.configure(api_key=config.GEMINI_API_KEY)
        client = genai.GenerativeModel(config.GEMINI_MODEL)
        logger.info(f"LLM backend: Gemini ({config.GEMINI_MODEL})")
        return ("gemini", client)

    else:
        raise ValueError(f"Unknown LLM_BACKEND: {backend}. Use 'openai' or 'gemini'.")


def _call_llm(backend_info: tuple, prompt: str, max_retries: int = 3) -> str:
    """Call LLM API with retry logic. Works with both OpenAI and Gemini."""
    backend, client = backend_info

    for attempt in range(max_retries):
        try:
            if backend == "openai":
                response = client.chat.completions.create(
                    model=config.OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                )
                return response.choices[0].message.content

            elif backend == "gemini":
                response = client.generate_content(prompt)
                return response.text

        except Exception as e:
            logger.warning(f"LLM call failed (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                logger.info(f"Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise


def _split_transcript_for_map(
    segments: list[AlignedSegment],
    chunk_minutes: int = None
) -> list[tuple[str, float, float]]:
    """
    Split aligned transcript into text chunks of ~chunk_minutes each.
    Returns list of (chunk_text, start_time, end_time).
    """
    chunk_sec = (chunk_minutes or config.SUMMARY_CHUNK_MINUTES) * 60

    if not segments:
        return []

    chunks = []
    current_lines = []
    chunk_start = segments[0].start
    current_time = chunk_start

    for seg in segments:
        elapsed = seg.start - chunk_start
        
        # Start new chunk if elapsed time exceeds target
        if elapsed >= chunk_sec and current_lines:
            chunk_text = "\n".join(current_lines)
            chunks.append((chunk_text, chunk_start, current_time))
            current_lines = []
            chunk_start = seg.start

        # Format segment text
        ts = format_timestamp(seg.start)
        line = f"{seg.speaker} [{ts}]: {seg.text}"
        current_lines.append(line)
        current_time = seg.end

    # Don't forget the last chunk
    if current_lines:
        chunk_text = "\n".join(current_lines)
        chunks.append((chunk_text, chunk_start, current_time))

    logger.info(f"Split transcript into {len(chunks)} chunks for summarization")
    return chunks


def map_phase(
    backend_info: tuple,
    transcript_chunks: list[tuple[str, float, float]]
) -> list[str]:
    """MAP phase: Summarize each transcript chunk independently."""
    summaries = []
    total = len(transcript_chunks)

    for i, (chunk_text, start_time, end_time) in enumerate(transcript_chunks):
        logger.info(f"MAP phase: Summarizing chunk {i+1}/{total}...")

        prompt = MAP_PROMPT.format(
            part_num=i + 1,
            total_parts=total,
            start_time=format_timestamp(start_time),
            end_time=format_timestamp(end_time),
            transcript_chunk=chunk_text
        )

        summary = _call_llm(backend_info, prompt)
        summaries.append(f"### Phần {i+1}/{total} ({format_timestamp(start_time)} - {format_timestamp(end_time)})\n\n{summary}")
        
        logger.info(f"  Chunk {i+1} summarized ({len(summary)} chars)")

    return summaries


def reduce_phase(
    backend_info: tuple,
    summaries: list[str],
    total_duration: float,
    num_speakers: int
) -> str:
    """REDUCE phase: Combine all chunk summaries into final meeting minutes."""
    logger.info(f"REDUCE phase: Generating final meeting minutes from {len(summaries)} summaries...")

    # Format duration
    hours = int(total_duration // 3600)
    minutes = int((total_duration % 3600) // 60)
    if hours > 0:
        duration_str = f"~{hours} giờ {minutes} phút"
    else:
        duration_str = f"~{minutes} phút"

    all_summaries = "\n\n---\n\n".join(summaries)

    prompt = REDUCE_PROMPT.format(
        total_parts=len(summaries),
        all_summaries=all_summaries,
        duration=duration_str,
        num_speakers=num_speakers
    )

    meeting_minutes = _call_llm(backend_info, prompt)
    logger.info(f"Meeting minutes generated ({len(meeting_minutes)} chars)")

    return meeting_minutes


def summarize(
    segments: list[AlignedSegment],
    total_duration: float
) -> str:
    """
    Full Map-Reduce summarization pipeline.
    
    Args:
        segments: Aligned transcript segments with speaker labels.
        total_duration: Total audio duration in seconds.
        
    Returns:
        Meeting minutes as Markdown string.
    """
    backend_info = _init_llm()

    # Split transcript into manageable chunks
    transcript_chunks = _split_transcript_for_map(segments)

    # MAP: summarize each chunk
    summaries = map_phase(backend_info, transcript_chunks)

    # REDUCE: combine into final meeting minutes
    num_speakers = len(set(seg.speaker for seg in segments))
    meeting_minutes = reduce_phase(backend_info, summaries, total_duration, num_speakers)

    return meeting_minutes
