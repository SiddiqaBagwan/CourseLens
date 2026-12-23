"""CourseLens Streamlit UI — a grounded course study assistant."""

import logging
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

from courselens.ui.service import (
    CourseRecord,
    ask_course_question,
    configure_api_secrets,
    format_page_badge,
    get_session_storage_paths,
    index_uploaded_course,
    load_course_registry,
)

logger = logging.getLogger(__name__)

_CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 860px;
    }
    .cl-header {
        margin-bottom: 1.25rem;
        padding-bottom: 0.9rem;
        border-bottom: 1px solid rgba(128, 128, 128, 0.22);
    }
    .cl-brand {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .cl-subtitle {
        font-size: 0.98rem;
        opacity: 0.78;
        margin-top: 0.25rem;
    }
    .cl-status-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.15rem;
    }
    .cl-ready {
        background: rgba(22, 163, 74, 0.14);
        color: #15803d;
    }
    .cl-preparing {
        background: rgba(37, 99, 235, 0.14);
        color: #1d4ed8;
    }
    .cl-failed {
        background: rgba(220, 38, 38, 0.14);
        color: #b91c1c;
    }
    .cl-empty-state {
        border: 1px dashed rgba(128, 128, 128, 0.35);
        border-radius: 12px;
        padding: 2rem 1.5rem;
        text-align: center;
        margin: 1.5rem 0;
    }
    .cl-empty-title {
        font-size: 1.12rem;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .cl-empty-body {
        font-size: 0.94rem;
        opacity: 0.8;
    }
    .cl-source-card {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.6rem;
        background: rgba(128, 128, 128, 0.04);
    }
    .cl-source-header {
        font-size: 0.82rem;
        font-weight: 600;
        opacity: 0.82;
        margin-bottom: 0.3rem;
    }
    .cl-source-text {
        font-size: 0.88rem;
        line-height: 1.45;
        white-space: pre-wrap;
    }
    .cl-sidebar-brand {
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }
    .cl-sidebar-caption {
        font-size: 0.82rem;
        opacity: 0.72;
        margin-bottom: 1rem;
    }
</style>
"""


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:12]
    upload_root, registry_path = get_session_storage_paths(st.session_state.session_id)
    st.session_state.upload_root = upload_root
    st.session_state.registry_path = registry_path

    if "courses" not in st.session_state:
        st.session_state.courses = load_course_registry(registry_path=registry_path)
    if "selected_course_id" not in st.session_state:
        courses: list[CourseRecord] = st.session_state.courses
        st.session_state.selected_course_id = courses[0]["id"] if courses else None
    if "chat_histories" not in st.session_state:
        st.session_state.chat_histories = {}
    if "pending_notice" not in st.session_state:
        st.session_state.pending_notice = None
    if "upload_nonce" not in st.session_state:
        st.session_state.upload_nonce = 0


def _get_selected_course() -> CourseRecord | None:
    selected_id = st.session_state.selected_course_id
    for course in st.session_state.courses:
        if course["id"] == selected_id:
            return course
    return None


def _render_status_badge(status: str) -> None:
    labels = {
        "ready": ("Ready", "cl-ready"),
        "preparing": ("Preparing", "cl-preparing"),
        "failed": ("Failed", "cl-failed"),
    }
    text, css_class = labels.get(status, ("Preparing", "cl-preparing"))
    st.markdown(
        f'<span class="cl-status-pill {css_class}">{text}</span>',
        unsafe_allow_html=True,
    )


def _run_indexing_with_progress(
    course_name: str,
    filename: str,
    pdf_bytes: bytes,
    retry_course_id: str | None = None,
) -> CourseRecord:
    status_box = st.status("Preparing your course…", expanded=True)
    stage_placeholder = status_box.empty()
    progress_bar = status_box.progress(0.0)

    def on_stage(message: str) -> None:
        stage_placeholder.write(message)

    def on_progress(done: int, total: int) -> None:
        if total > 0:
            progress_bar.progress(min(done / total, 1.0))

    record = index_uploaded_course(
        course_name=course_name,
        filename=filename,
        pdf_bytes=pdf_bytes,
        records=st.session_state.courses,
        upload_root=st.session_state.upload_root,
        registry_path=st.session_state.registry_path,
        on_stage=on_stage,
        on_progress=on_progress,
        retry_course_id=retry_course_id,
    )

    if record["status"] == "ready":
        progress_bar.progress(1.0)
        status_box.update(label="Ready", state="complete", expanded=False)
        st.session_state.selected_course_id = record["id"]
        st.session_state.pending_notice = ("success", "Your course is ready. Ask a question.")
    else:
        status_box.update(label="Failed", state="error", expanded=False)
        st.session_state.selected_course_id = record["id"]
        st.session_state.pending_notice = (
            "error",
            record["error_message"]
            or "We couldn't prepare this course. Please try again.",
        )
    return record


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<div class="cl-sidebar-brand">CourseLens</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="cl-sidebar-caption">Your course study assistant</div>',
            unsafe_allow_html=True,
        )

        st.subheader("Course Library")
        courses: list[CourseRecord] = st.session_state.courses
        if courses:
            options = [c["id"] for c in courses]
            name_by_id = {c["id"]: c["name"] for c in courses}
            current_index = (
                options.index(st.session_state.selected_course_id)
                if st.session_state.selected_course_id in options
                else 0
            )
            chosen_id = st.radio(
                "Select a course",
                options=options,
                index=current_index,
                format_func=lambda cid: name_by_id[cid],
                label_visibility="collapsed",
            )
            if chosen_id != st.session_state.selected_course_id:
                st.session_state.selected_course_id = chosen_id
                st.rerun()

            selected = _get_selected_course()
            if selected is not None:
                _render_status_badge(selected["status"])
                st.caption(selected["filename"])
                if selected["status"] == "failed":
                    if selected.get("pdf_path") and Path(selected["pdf_path"]).exists():
                        if st.button("Retry", key=f"retry_{selected['id']}", use_container_width=True):
                            pdf_bytes = Path(selected["pdf_path"]).read_bytes()
                            _run_indexing_with_progress(
                                course_name=selected["name"],
                                filename=selected["filename"],
                                pdf_bytes=pdf_bytes,
                                retry_course_id=selected["id"],
                            )
                            st.rerun()
        else:
            st.caption("No courses added yet.")

        st.divider()
        st.subheader("Add a Course")
        with st.form(key=f"add_course_form_{st.session_state.upload_nonce}", clear_on_submit=False):
            new_course_name = st.text_input(
                "Course name",
                placeholder="e.g., Operating Systems",
            )
            uploaded_file = st.file_uploader(
                "Upload course PDF",
                type=["pdf"],
                help="Upload your lecture notes or course textbook PDF.",
            )
            submitted = st.form_submit_button("Add Course", use_container_width=True)

        if submitted:
            if not new_course_name.strip():
                st.warning("Please enter a course name before adding your PDF.")
            elif uploaded_file is None:
                st.warning("Please select a PDF file to upload.")
            else:
                pdf_bytes = uploaded_file.getvalue()
                _run_indexing_with_progress(
                    course_name=new_course_name.strip(),
                    filename=uploaded_file.name,
                    pdf_bytes=pdf_bytes,
                )
                st.session_state.upload_nonce += 1
                st.rerun()


def _render_sources(excerpts: list[dict[str, Any]]) -> None:
    if not excerpts:
        return
    label = "Source" if len(excerpts) == 1 else f"Sources ({len(excerpts)})"
    with st.expander(label, expanded=False):
        for item in excerpts:
            page_text = format_page_badge(int(item["start_page"]), int(item["end_page"]))
            section = item.get("section_id")
            header = f"{page_text} · Section {section}" if section else page_text
            st.markdown(
                f"""
                <div class="cl-source-card">
                    <div class="cl-source-header">{header}</div>
                    <div class="cl-source-text">{item.get("excerpt", "").replace("<", "&lt;").replace(">", "&gt;")}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_message(msg: dict[str, Any]) -> None:
    role = msg["role"]
    with st.chat_message(role):
        if role == "assistant":
            if msg.get("insufficient_evidence"):
                st.info(
                    "Your course notes don't seem to contain enough information to answer that question."
                )
            st.markdown(msg["content"])
            _render_sources(msg.get("source_excerpts", []))
        else:
            st.markdown(msg["content"])


def _render_main_panel() -> None:
    selected = _get_selected_course()

    st.markdown(
        """
        <div class="cl-header">
            <div class="cl-brand">CourseLens</div>
            <div class="cl-subtitle">Ask questions and get clear answers grounded in your course notes, complete with page citations.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.pending_notice is not None:
        level, text = st.session_state.pending_notice
        if level == "success":
            st.success(text)
        else:
            st.error(text)
        st.session_state.pending_notice = None

    if selected is None:
        st.markdown(
            """
            <div class="cl-empty-state">
                <div class="cl-empty-title">Welcome to CourseLens</div>
                <div class="cl-empty-body">Select a course or upload your first PDF from the sidebar to start studying.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    course_id = selected["id"]
    history: list[dict[str, Any]] = st.session_state.chat_histories.setdefault(course_id, [])

    if selected["status"] == "preparing":
        st.info("Your course is being prepared. Please wait a moment before asking a question.")
    elif selected["status"] == "failed":
        st.error(
            selected.get("error_message")
            or "We couldn't prepare this course. Use Retry in the sidebar to try again."
        )

    if not history and selected["status"] == "ready":
        st.markdown(
            f"""
            <div class="cl-empty-state">
                <div class="cl-empty-title">Ready to study {selected["name"]}</div>
                <div class="cl-empty-body">Ask about a concept, definition, comparison, or practice question from your notes.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for msg in history:
        _render_message(msg)

    is_ready = selected["status"] == "ready"
    with st.form(key=f"ask_form_{course_id}", clear_on_submit=True):
        col_input, col_btn = st.columns([5, 1])
        with col_input:
            question = st.text_input(
                "Ask a question",
                placeholder=(
                    f"Ask anything about {selected['name']}…"
                    if is_ready
                    else "Select a ready course to ask a question"
                ),
                label_visibility="collapsed",
                disabled=not is_ready,
            )
        with col_btn:
            ask_clicked = st.form_submit_button(
                "Ask",
                disabled=not is_ready,
                use_container_width=True,
            )

    if ask_clicked and is_ready:
        clean_q = question.strip()
        if not clean_q:
            st.warning("Please type a question first.")
            return

        history.append({"role": "user", "content": clean_q})
        with st.spinner("Finding answers in your course notes…"):
            try:
                result = ask_course_question(selected, clean_q)
                is_insufficient = result["insufficient_evidence"] or (
                    result["verified"] and not result["cited_labels"]
                )
                history.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "source_excerpts": result.get("source_excerpts", []),
                        "insufficient_evidence": is_insufficient,
                    }
                )
            except RuntimeError as exc:
                logger.exception("Generation configuration error for course '%s'", course_id)
                msg = str(exc).lower()
                if "no llm provider" in msg or "api_key" in msg:
                    user_msg = (
                        "CourseLens isn't connected to an AI provider yet. "
                        "Please check your server configuration and try again."
                    )
                else:
                    user_msg = "I couldn't answer that right now. Please try again in a moment."
                history.append(
                    {
                        "role": "assistant",
                        "content": user_msg,
                        "source_excerpts": [],
                        "insufficient_evidence": False,
                    }
                )
            except Exception:
                logger.exception("Unexpected error answering question for course '%s'", course_id)
                history.append(
                    {
                        "role": "assistant",
                        "content": (
                            "Sorry, something went wrong while looking up your answer. "
                            "Please try asking again."
                        ),
                        "source_excerpts": [],
                        "insufficient_evidence": False,
                    }
                )
        st.rerun()


def main() -> None:
    """Entry point for the CourseLens Streamlit application."""
    st.set_page_config(
        page_title="CourseLens — Course Study Assistant",
        page_icon="📘",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    configure_api_secrets(getattr(st, "secrets", None))
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()
    _render_sidebar()
    _render_main_panel()


if __name__ == "__main__":
    main()
