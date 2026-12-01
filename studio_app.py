"""Local browser dashboard for CINEMA OS. Run with: streamlit run studio_app.py."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import tempfile

import streamlit as st

from cinema_os.studio import PRESETS, run_pipeline


APP_ROOT = Path(__file__).resolve().parent
SUPPORTED_VIDEO_TYPES = ["mp4", "mov", "m4v", "avi", "mkv", "webm"]


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return cleaned[:80] or "video"


def build_shot_rows(report: dict) -> list[dict]:
    sequence = report.get("sequence_intelligence", {})
    shots = sequence.get("shots", [])
    rows = []
    for shot in shots:
        camera = shot.get("camera_motion") or {}
        entities = shot.get("detected_entities") or {}
        lighting = shot.get("lighting_and_color") or {}
        measurements = lighting.get("median_measurements", {})
        rows.append({
            "Shot": shot.get("shot_number"),
            "Start (s)": shot.get("start_seconds"),
            "End (s)": shot.get("end_seconds"),
            "Duration (s)": shot.get("duration_seconds"),
            "Camera movement candidate": camera.get("dominant_movement_candidate") or "Not analyzed",
            "Detected classes": ", ".join(entities.get("class_detection_observations", {}).keys()) or "Not analyzed",
            "Mean luminance": measurements.get("mean_luminance_0_255"),
            "Mean saturation": measurements.get("mean_saturation_0_255"),
        })
    return rows


def render_report(report: dict, report_name: str, saved_path: str | None) -> None:
    input_info = report.get("input", {})
    sequence = report.get("sequence_intelligence", {})
    shots = report.get("shot_detection", {}).get("shots", [])
    camera = report.get("camera_intelligence", {})
    objects = report.get("object_detection", {})
    lighting = report.get("lighting_intelligence", {})
    resolution = input_info.get("resolution", {})
    duration = input_info.get("duration_seconds", 0)

    st.success(f"Analysis complete: {report_name}")
    metrics = st.columns(4)
    metrics[0].metric("Duration", f"{duration:.1f} sec" if isinstance(duration, (int, float)) else "—")
    metrics[1].metric("Resolution", f'{resolution.get("width", "—")} × {resolution.get("height", "—")}')
    metrics[2].metric("Detected shots", len(shots))
    metrics[3].metric("Detected cuts", report.get("shot_detection", {}).get("detected_transition_count", 0))

    if saved_path:
        st.caption(f"Saved locally: {saved_path}")

    report_bytes = json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
    st.download_button(
        "Download complete JSON report",
        data=report_bytes,
        file_name=f"{safe_stem(report_name)}_cinema_os_report.json",
        mime="application/json",
        use_container_width=True,
        key="download_cinema_os_report",
    )

    overview_tab, shots_tab, color_tab, camera_tab, ai_tab, raw_tab = st.tabs([
        "Overview", "Shot list", "Lighting & color", "Camera movement", "AI detection", "Full report"
    ])

    with overview_tab:
        st.subheader("Analysis summary")
        st.write(PRESETS.get(report.get("studio_run", {}).get("preset", ""), {}).get("description", ""))
        if sequence:
            summary = sequence.get("summary", {})
            st.write({
                "Shots in sequence report": summary.get("shot_count", 0),
                "Adjacent transitions compared": summary.get("adjacent_transition_count", 0),
                "Camera frame pairs assigned to shots": summary.get("camera_frame_pairs_assigned_to_shots", 0),
                "Lighting/color shot profiles": summary.get("shots_with_lighting_color_profile", 0),
            })
            st.subheader("Shot-to-shot cues")
            transitions = sequence.get("adjacent_shot_cues", [])
            if transitions:
                st.dataframe(transitions, use_container_width=True, hide_index=True)
            else:
                st.info("No adjacent-shot transitions were available.")
        else:
            st.info("This preset produced the base technical report. Choose Director review for camera and lighting/color comparisons.")

    with shots_tab:
        st.subheader("Shot list")
        rows = build_shot_rows(report)
        if rows:
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("No shot intervals were returned.")

    with color_tab:
        st.subheader("Lighting and color by shot")
        profiles = lighting.get("shot_profiles", [])
        if profiles:
            import pandas as pd

            luminance_rows = []
            rgb_rows = []
            for profile in profiles:
                values = profile.get("median_measurements", {})
                rgb = profile.get("median_rgb_channel_means_0_255", {})
                label = f'Shot {profile.get("shot_number")}'
                luminance_rows.append({
                    "Shot": label,
                    "Mean luminance": values.get("mean_luminance_0_255"),
                    "Mean saturation": values.get("mean_saturation_0_255"),
                })
                rgb_rows.append({
                    "Shot": label,
                    "Red": rgb.get("red"),
                    "Green": rgb.get("green"),
                    "Blue": rgb.get("blue"),
                })
            st.caption("Display-referred pixel statistics, not calibrated exposure or colorimetry.")
            st.line_chart(pd.DataFrame(luminance_rows).set_index("Shot"))
            st.subheader("RGB channel means")
            st.line_chart(pd.DataFrame(rgb_rows).set_index("Shot"))
            st.dataframe(profiles, use_container_width=True, hide_index=True)
        else:
            st.info("Lighting/color analysis was not enabled in this preset.")

    with camera_tab:
        st.subheader("Camera movement candidates")
        if camera:
            st.write(camera.get("summary", {}))
            st.dataframe(camera.get("pairwise_measurements", []), use_container_width=True, hide_index=True)
            st.caption("These are estimates from global image motion. They are not camera metadata or proof of a physical camera move.")
        else:
            st.info("Camera analysis is included in Director review and Full AI analysis.")

    with ai_tab:
        st.subheader("Object detection")
        if objects:
            st.write(objects.get("summary", {}))
            st.write("Detected class observations")
            st.json(objects.get("summary", {}).get("class_detection_observations", {}))
            st.write("Temporary tracks")
            st.dataframe(objects.get("tracks", []), use_container_width=True, hide_index=True)
            st.caption("The detector uses supported object categories. Temporary track IDs are not actor identity.")
        else:
            st.info("AI object detection is optional. Full AI analysis requires a compatible PyTorch installation and may download model weights the first time it runs.")

    with raw_tab:
        st.subheader("Complete machine-readable report")
        st.json(report)


st.set_page_config(
    page_title="CINEMA OS Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px;}
    [data-testid="stMetric"] {background: rgba(128,128,128,0.08); padding: 14px; border-radius: 10px;}
    .studio-subtitle {color: #9aa4b2; font-size: 1.02rem; margin-top: -0.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("🎬 CINEMA OS Studio")
st.markdown('<div class="studio-subtitle">A local filmmaking analysis workspace. Choose a video, select a review mode, and run.</div>', unsafe_allow_html=True)
st.caption("Processing runs on this computer. The uploaded clip is staged in a temporary local file and removed after analysis. Reports are saved only when you choose that option.")

with st.sidebar:
    st.header("Analysis setup")
    preset = st.selectbox(
        "Review mode",
        options=list(PRESETS.keys()),
        index=1,
        help="Quick scan is the fastest. Director review adds camera and lighting/color analysis. Full AI analysis also runs object detection.",
    )
    st.caption(PRESETS[preset]["description"])
    sample_rate = st.slider("Frame sampling (frames/sec)", 0.5, 5.0, 2.0, 0.5)
    max_width = st.select_slider("Analysis frame width", options=[320, 480, 640, 960, 1280], value=640)
    st.divider()
    st.subheader("AI detection settings")
    detection_device = st.selectbox("Compute device", ["auto", "cuda", "cpu"], index=0)
    detection_rate = st.slider("Detection sampling (frames/sec)", 0.25, 2.0, 0.5, 0.25)
    detection_threshold = st.slider("Detection confidence threshold", 0.1, 0.95, 0.5, 0.05)
    detection_model = st.text_input("Detection model", value="facebook/detr-resnet-50")
    local_model_only = st.checkbox("Use cached model only", value=False, help="Avoid downloading model files. The model must already exist in the local Hugging Face cache.")
    st.divider()
    save_report = st.checkbox("Save report in the local reports folder", value=True)
    st.caption("Studio dashboard requires Python 3.11 or newer.")

uploaded_file = st.file_uploader(
    "Choose a video file",
    type=SUPPORTED_VIDEO_TYPES,
    help="Supported containers: MP4, MOV, M4V, AVI, MKV, and WebM. Actual codec support depends on your local OpenCV build.",
)
if uploaded_file is not None:
    st.write(f"**Selected:** {uploaded_file.name} · {uploaded_file.size / (1024 * 1024):.1f} MB")
    with st.expander("Preview source video", expanded=False):
        st.video(uploaded_file.getvalue())

run_button = st.button(
    "Run CINEMA OS analysis",
    type="primary",
    use_container_width=True,
    disabled=uploaded_file is None,
)

if run_button and uploaded_file is not None:
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary.write(uploaded_file.getbuffer())
            temporary_path = Path(temporary.name)

        with st.status("Preparing local analysis…", expanded=True) as status:
            def update_stage(message: str) -> None:
                status.update(label=message, state="running", expanded=True)

            report = run_pipeline(
                temporary_path,
                preset=preset,
                sample_rate=sample_rate,
                detection_sample_rate=detection_rate,
                detection_device=detection_device,
                detection_model=detection_model,
                detection_threshold=detection_threshold,
                max_analysis_width=max_width,
                local_model_only=local_model_only,
                progress_callback=update_stage,
            )
            status.update(label="CINEMA OS analysis complete", state="complete", expanded=False)

        report_name = uploaded_file.name
        saved_path = None
        if save_report:
            output_folder = APP_ROOT / "reports"
            output_folder.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            destination = output_folder / f"{safe_stem(uploaded_file.name)}_{timestamp}.json"
            destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            saved_path = str(destination)

        st.session_state["cinema_os_last_report"] = report
        st.session_state["cinema_os_last_report_name"] = report_name
        st.session_state["cinema_os_last_report_path"] = saved_path

    except Exception as exc:
        st.error(f"Analysis could not complete: {exc}")
        if preset == "Full AI analysis":
            st.info("Full AI analysis needs PyTorch plus the optional detection packages. Install a PyTorch build for this PC from pytorch.org/get-started/locally, then run: python -m pip install -e \".[detection]\"")
        st.stop()
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

if "cinema_os_last_report" in st.session_state:
    st.divider()
    render_report(
        st.session_state["cinema_os_last_report"],
        st.session_state.get("cinema_os_last_report_name", "video"),
        st.session_state.get("cinema_os_last_report_path"),
    )
else:
    st.info("Your workspace is ready. Upload a clip above and press Run CINEMA OS analysis.")
