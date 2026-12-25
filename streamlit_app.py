from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

load_dotenv(ROOT_DIR / ".env")

from config import Settings  # noqa: E402
from media import MediaError, extract_audio_wav, extract_frames, ffmpeg_available, probe_video  # noqa: E402
from pdf_report import generate_pdf_report  # noqa: E402
from providers import MultimodalClient, ProviderError, transcribe_audio  # noqa: E402
from schemas import AnalysisResponse, NarrationTranscript  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SHEET_EXTS = {".jpg", ".jpeg", ".png", ".pdf"}
VIDEO_EXTS = {".mp4", ".webm"}

SECRET_KEYS = (
    "MULTIMODAL_PROVIDER",
    "STT_PROVIDER",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_MULTIMODAL_MODEL",
    "OPENAI_STT_MODEL",
    "MAX_IMAGE_SIZE_MB",
    "MAX_SHEET_SIZE_MB",
    "MAX_PDF_PAGES",
    "MAX_VIDEO_SIZE_MB",
    "MAX_VIDEO_DURATION_SECONDS",
    "MAX_SAMPLED_FRAMES",
)


def _load_streamlit_secrets() -> None:
    """Copy Streamlit Cloud secrets into os.environ when present."""
    try:
        secrets = st.secrets
    except Exception:
        return
    for key in SECRET_KEYS:
        try:
            if key in secrets and str(secrets[key]).strip():
                os.environ[key] = str(secrets[key]).strip()
        except Exception:
            continue


def _ext(filename: str | None) -> str:
    return Path(filename or "").suffix.lower()


def _detect_mime(data: bytes, ext: str, allowed: set[str], label: str) -> str:
    if ext not in allowed:
        raise ValueError(f"{label}: Unsupported file type '{ext or 'none'}'.")
    if not data:
        raise ValueError(f"{label}: File is empty.")
    if ext in {".jpg", ".jpeg"} and data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if ext == ".png" and data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if ext == ".pdf" and data.startswith(b"%PDF-"):
        return "application/pdf"
    if ext == ".mp4" and len(data) >= 12 and data[4:8] == b"ftyp":
        return "video/mp4"
    if ext == ".webm" and data.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    raise ValueError(f"{label}: File content does not match the {ext} format.")


def _run_analysis(
    *,
    settings: Settings,
    pic_file,
    sheet_files: list,
    vid_file,
) -> AnalysisResponse:
    pic_ext = _ext(pic_file.name)
    pic_bytes = pic_file.getvalue()
    if len(pic_bytes) > settings.max_image_size_mb * 1024 * 1024:
        raise ValueError(f"Original picture exceeds {settings.max_image_size_mb} MB.")
    pic_mime = _detect_mime(pic_bytes, pic_ext, IMAGE_EXTS, "Original picture")

    sheet_blobs: list[tuple[bytes, str]] = []
    total_pages = 0
    for idx, sheet in enumerate(sheet_files, start=1):
        s_ext = _ext(sheet.name)
        s_bytes = sheet.getvalue()
        if len(s_bytes) > settings.max_sheet_size_mb * 1024 * 1024:
            raise ValueError(f"Answer sheet {idx} exceeds {settings.max_sheet_size_mb} MB.")
        s_mime = _detect_mime(s_bytes, s_ext, SHEET_EXTS, f"Answer sheet {idx}")
        if s_mime == "application/pdf":
            try:
                pages = len(PdfReader(io.BytesIO(s_bytes)).pages)
            except Exception as exc:
                raise ValueError(f"Answer sheet {idx}: Invalid PDF file.") from exc
            total_pages += pages
        else:
            total_pages += 1
        if total_pages > settings.max_pdf_pages:
            raise ValueError(
                f"Answer sheet total pages ({total_pages}) exceed limit of {settings.max_pdf_pages}."
            )
        sheet_blobs.append((s_bytes, s_mime))

    vid_ext = _ext(vid_file.name)
    vid_bytes = vid_file.getvalue()
    if len(vid_bytes) > settings.max_video_size_mb * 1024 * 1024:
        raise ValueError(f"Narration video exceeds {settings.max_video_size_mb} MB.")
    _detect_mime(vid_bytes, vid_ext, VIDEO_EXTS, "Narration video")

    notices: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ppdt_") as tmp_str:
        tmp_dir = Path(tmp_str)
        vid_path = tmp_dir / f"narration{vid_ext}"
        vid_path.write_bytes(vid_bytes)

        client = MultimodalClient(settings)

        handwritten = None
        with st.spinner("Reading handwritten answer sheet..."):
            try:
                handwritten = client.read_handwritten_sheet(sheet_blobs)
            except ProviderError as exc:
                notices.append(f"Handwritten sheet analysis failed: {exc}")

        picture_obs = None
        with st.spinner("Inspecting original PP&DT picture..."):
            try:
                picture_obs = client.inspect_picture((pic_bytes, pic_mime))
            except ProviderError as exc:
                notices.append(f"Picture inspection failed: {exc}")

        comparison = None
        story_review = None
        if handwritten and picture_obs:
            with st.spinner("Comparing characters and reviewing story..."):
                try:
                    comparison = client.compare_characters(handwritten, picture_obs)
                except ProviderError as exc:
                    notices.append(f"Character comparison failed: {exc}")
                try:
                    story_review = client.review_story(handwritten, picture_obs)
                except ProviderError as exc:
                    notices.append(f"Story review failed: {exc}")

        transcript: NarrationTranscript | None = None
        narration_comparison = None
        visual_obs = None

        if not ffmpeg_available():
            notices.append(
                "FFmpeg/ffprobe is not installed on PATH; audio transcription and video frame review were skipped."
            )
        else:
            with st.spinner("Processing narration video (audio & sampled frames)..."):
                try:
                    info = probe_video(vid_path)
                    if (
                        info.duration_seconds is not None
                        and info.duration_seconds > settings.max_video_duration_seconds
                    ):
                        raise ValueError(
                            f"Video duration ({info.duration_seconds:.0f}s) exceeds limit of "
                            f"{settings.max_video_duration_seconds}s."
                        )

                    if not info.has_audio:
                        transcript = NarrationTranscript(
                            has_audio=False,
                            audio_note="No audio track found in the uploaded video.",
                            duration_seconds=info.duration_seconds,
                        )
                        notices.append(
                            "Uploaded video has no audio track; narration transcription was skipped."
                        )
                    else:
                        audio_path = extract_audio_wav(vid_path, tmp_dir / "audio.wav")
                        try:
                            transcript = transcribe_audio(audio_path, info.duration_seconds, settings)
                        except ProviderError as exc:
                            notices.append(f"Speech-to-text failed: {exc}")

                        if handwritten and transcript and transcript.full_text:
                            try:
                                narration_comparison = client.compare_narration(handwritten, transcript)
                            except ProviderError as exc:
                                notices.append(f"Story-vs-narration comparison failed: {exc}")

                    extracted_frames = extract_frames(
                        vid_path,
                        tmp_dir / "frames",
                        info.duration_seconds,
                        max_frames=settings.max_sampled_frames,
                    )
                    if extracted_frames:
                        try:
                            visual_obs = client.review_frames(
                                [(ts, p.read_bytes()) for ts, p in extracted_frames]
                            )
                        except ProviderError as exc:
                            notices.append(f"Sampled-frame review failed: {exc}")
                except ValueError:
                    raise
                except MediaError as exc:
                    notices.append(f"Video processing failed: {exc}")

        suggestions = []
        if any([comparison, story_review, narration_comparison]):
            with st.spinner("Generating improvement suggestions..."):
                try:
                    suggestions = client.suggest_improvements(
                        comparison, story_review, narration_comparison
                    )
                except ProviderError as exc:
                    notices.append(f"Improvement suggestions failed: {exc}")

    return AnalysisResponse(
        notices=notices,
        character_comparison=comparison,
        handwritten_sheet=handwritten,
        picture_observation=picture_obs,
        story_review=story_review,
        narration_transcript=transcript,
        narration_comparison=narration_comparison,
        visual_observations=visual_obs,
        improvement_suggestions=suggestions,
    )


def _render_results(res: AnalysisResponse) -> None:
    pdf_bytes = generate_pdf_report(res)
    dl_col, _ = st.columns([2, 4])
    dl_col.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name="ppdt_analysis_report.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )

    if res.notices:
        st.warning("**Processing notices:**\n" + "\n".join(f"- {n}" for n in res.notices))

    st.subheader("1. Character Identification Comparison")
    if res.character_comparison:
        st.write(res.character_comparison.summary)
        if res.character_comparison.rows:
            st.dataframe(
                [row.model_dump() for row in res.character_comparison.rows],
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Character comparison unavailable.")

    st.subheader("2. Extracted Handwritten Story (Read-Only)")
    if res.handwritten_sheet:
        sheet = res.handwritten_sheet
        col_a, col_b = st.columns(2)
        col_a.metric("Recorded character count", sheet.character_count if sheet.character_count is not None else sheet.character_count_raw)
        col_b.metric("Main character", sheet.main_character)
        if sheet.characters:
            st.dataframe(
                [c.model_dump() for c in sheet.characters],
                use_container_width=True,
                hide_index=True,
            )
        st.text_area("Extracted story text", value=sheet.story_text, height=200, disabled=True)
        if sheet.uncertain_notes:
            st.caption("Uncertain handwriting notes: " + " | ".join(sheet.uncertain_notes))
    else:
        st.info("Handwritten sheet extraction unavailable.")

    st.subheader("3. Independent Picture Observation")
    if res.picture_observation:
        obs = res.picture_observation
        st.write(obs.scene_summary)
        st.caption(f"Clarity: {obs.clarity_note}")
        c1, c2 = st.columns(2)
        c1.metric("Clearly visible figures", obs.clearly_visible_count)
        c2.metric("Uncertain figures", obs.uncertain_count)
        if obs.figures:
            st.dataframe(
                [f.model_dump() for f in obs.figures],
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Picture observation unavailable.")

    st.subheader("4. Written Story Review")
    if res.story_review:
        st.write(res.story_review.summary)
        for item in res.story_review.items:
            with st.container(border=True):
                st.markdown(f"**{item.area}**")
                st.write(item.feedback)
                if item.example_from_story:
                    st.caption(f"Example: \"{item.example_from_story}\"")
                if item.note:
                    st.caption(item.note)
        if res.story_review.imaginative_additions:
            st.caption(
                "Imaginative additions: " + ", ".join(res.story_review.imaginative_additions)
            )
    else:
        st.info("Story review unavailable.")

    st.subheader("5. Narration Transcript & Delivery Metrics")
    if res.narration_transcript:
        tr = res.narration_transcript
        st.caption(tr.audio_note)
        if tr.transcription_uncertain:
            st.warning("Some segments of the transcript may be uncertain.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Video duration", f"{tr.duration_seconds:.1f}s" if tr.duration_seconds is not None else "N/A")
        m2.metric("Speech duration", f"{tr.speech_duration_seconds:.1f}s" if tr.speech_duration_seconds is not None else "N/A")
        m3.metric("Words per minute", f"{tr.words_per_minute:.1f}" if tr.words_per_minute is not None else "N/A")
        if tr.wpm_denominator_note:
            st.caption(tr.wpm_denominator_note)
        if tr.full_text:
            st.text_area("Full transcript", value=tr.full_text, height=160, disabled=True)
        if tr.segments:
            st.dataframe(
                [s.model_dump() for s in tr.segments],
                use_container_width=True,
                hide_index=True,
            )
        if tr.pauses:
            st.markdown("**Notable pauses**")
            st.dataframe(
                [p.model_dump() for p in tr.pauses],
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Narration transcript unavailable.")

    st.subheader("6. Written Story vs Spoken Narration")
    if res.narration_comparison:
        st.write(res.narration_comparison.summary)
        if res.narration_comparison.items:
            st.dataframe(
                [i.model_dump() for i in res.narration_comparison.items],
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Story-vs-narration comparison unavailable.")

    st.subheader("7. Sampled Video-Frame Observations")
    if res.visual_observations:
        vo = res.visual_observations
        st.caption(vo.disclaimer)
        if vo.items:
            st.dataframe(
                [i.model_dump() for i in vo.items],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No sampled-frame observations returned.")
    else:
        st.info("Sampled-frame review unavailable.")

    st.subheader("8. Practical Improvement Suggestions")
    if res.improvement_suggestions:
        for idx, sug in enumerate(res.improvement_suggestions, start=1):
            with st.container(border=True):
                st.markdown(f"**{idx}. {sug.title}**")
                st.write(sug.suggestion)
                st.caption(f"Evidence: {sug.evidence}")
    else:
        st.info("Improvement suggestions unavailable.")


def main() -> None:
    st.set_page_config(page_title="PP&DT Analysis", page_icon="📝", layout="wide")
    _load_streamlit_secrets()
    settings = Settings()

    st.title("PP&DT Analysis")
    st.caption("Post-session upload and review (no database or saved history)")

    missing = settings.missing_config_message()
    if missing:
        st.error(missing + " Add the required keys in `.env` (local) or Streamlit Cloud Secrets.")

    if not ffmpeg_available():
        st.warning(
            "**FFmpeg missing:** Install FFmpeg on `PATH` (or add `ffmpeg` to `packages.txt` on Streamlit Cloud) "
            "to enable audio transcription and sampled video-frame review."
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**1. Original PP&DT picture**")
        st.caption(f"JPG or PNG · max {settings.max_image_size_mb} MB")
        pic_file = st.file_uploader(
            "Upload original picture",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            label_visibility="collapsed",
        )
        if pic_file:
            st.image(pic_file, use_container_width=True)

    with c2:
        st.markdown("**2. Handwritten character details & story**")
        st.caption(f"JPG, PNG or PDF · max {settings.max_pdf_pages} pages")
        sheet_files = st.file_uploader(
            "Upload handwritten sheet(s)",
            type=["jpg", "jpeg", "png", "pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if sheet_files:
            for sf in sheet_files:
                if _ext(sf.name) in IMAGE_EXTS:
                    st.image(sf, caption=sf.name, use_container_width=True)
                else:
                    st.caption(f"PDF: {sf.name}")

    with c3:
        st.markdown("**3. Recorded narration video**")
        st.caption(f"MP4 or WebM · max {settings.max_video_size_mb} MB / {settings.max_video_duration_seconds}s")
        vid_file = st.file_uploader(
            "Upload narration video",
            type=["mp4", "webm"],
            accept_multiple_files=False,
            label_visibility="collapsed",
        )
        if vid_file:
            st.video(vid_file)

    ready = bool(pic_file and sheet_files and vid_file and not missing)
    col_btn, _ = st.columns([1, 5])
    analyse_clicked = col_btn.button("Analyse", type="primary", disabled=not ready, use_container_width=True)

    if analyse_clicked:
        try:
            result = _run_analysis(
                settings=settings,
                pic_file=pic_file,
                sheet_files=sheet_files,
                vid_file=vid_file,
            )
            st.session_state["analysis_result"] = result
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

    if "analysis_result" in st.session_state:
        st.divider()
        _render_results(st.session_state["analysis_result"])


if __name__ == "__main__":
    main()
