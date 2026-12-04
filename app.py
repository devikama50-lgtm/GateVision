

from __future__ import annotations

import tempfile
import base64
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from advisor_notifications import notify_assigned_advisors
from gatevision_service import (
    BOOKING_PATH,
    STAFF_PATH,
    VIDEO_PATH,
    analyze_video,
    assign_walkin_staff,
    get_advisor_availability,
    load_model,
    load_ocr,
    normalize_plate,
    save_notifications,
)


st.set_page_config(page_title="GateVision | Gate Desk", page_icon=":material/directions_car:", layout="wide")

_WEBCAM = st.components.v2.component(
    "gatevision_webcam_capture",
    html="""
<div id="webcam-root">
  <video id="webcam-preview" autoplay playsinline muted style="width:100%;max-height:360px;border-radius:12px;background:#111"></video>
  <div style="display:flex;gap:8px;margin-top:8px">
    <button id="webcam-start" type="button">Start webcam scan</button>
    <button id="webcam-stop" type="button" disabled>Stop recording</button>
  </div>
  <p id="webcam-message" role="status">Allow camera access when your browser asks.</p>
</div>
""",
    js="""
export default function(component) {
  const {data, parentElement, setTriggerValue} = component;
  const root = parentElement.querySelector('#webcam-root');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = 'true';
  const video = root.querySelector('#webcam-preview');
  const start = root.querySelector('#webcam-start');
  const stop = root.querySelector('#webcam-stop');
  const message = root.querySelector('#webcam-message');
  let stream = null, recorder = null, chunks = [];
  const duration = Number(data?.duration || 30);
  start.onclick = async () => {
    try {
      stream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
      video.srcObject = stream;
      const options = MediaRecorder.isTypeSupported('video/webm;codecs=vp8')
        ? {mimeType: 'video/webm;codecs=vp8'} : {};
      recorder = new MediaRecorder(stream, options);
      chunks = [];
      recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      recorder.onstop = async () => {
        const blob = new Blob(chunks, {type: recorder.mimeType || 'video/webm'});
        const bytes = new Uint8Array(await blob.arrayBuffer());
        let binary = '';
        for (let i = 0; i < bytes.length; i += 0x8000)
          binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
        setTriggerValue('recording', {mime: blob.type, base64: btoa(binary)});
        if (stream) stream.getTracks().forEach(track => track.stop());
        stop.disabled = true;
        message.textContent = 'Recording ready. Click Scan live camera below.';
        start.disabled = false;
      };
      recorder.start(1000);
      start.disabled = true; stop.disabled = false;
      message.textContent = `Recording for up to ${duration} seconds…`;
      window.setTimeout(() => { if (recorder?.state === 'recording') recorder.stop(); }, duration * 1000);
    } catch (error) {
      message.textContent = `Could not access webcam: ${error.message}`;
    }
  };
  stop.onclick = () => {
    stop.disabled = true;
    if (recorder?.state === 'recording') recorder.stop();
    if (stream) stream.getTracks().forEach(track => track.stop());
  };
}
""",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
.stApp { background: #f4f7fb; color: #152238; font-family: 'DM Sans', sans-serif; }
.block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
h1, h2, h3 { font-family: 'Manrope', sans-serif; letter-spacing: -0.035em; }
.hero { background: linear-gradient(115deg,#10223d,#173b62 62%,#167d82); border-radius: 22px; padding: 28px 34px; color: white; margin-bottom: 22px; }
.hero-kicker { color:#a7dce0; font-weight:700; text-transform:uppercase; letter-spacing:.14em; font-size:11px; }
.hero h1 { color:white; margin:.35rem 0 .3rem; font-size:34px; }
.hero p { color:#d4e1ee; margin:0; font-size:15px; }
.section-label { color:#738197; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.1em; }
div[data-testid="stMetric"] { background:white; border:1px solid #e5ebf2; border-radius:15px; padding:14px 18px; }
div[data-testid="stMetric"] label { color:#738197; }
</style>
<div class="hero">
  <div class="hero-kicker">GateVision · Service centre operations</div>
  <h1>Vehicle arrival desk</h1>
  <p>Automatic plate recognition, booking lookup, and staff arrival assignments.</p>
</div>
""",
    unsafe_allow_html=True,
)


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path).fillna("")


@st.cache_resource(show_spinner=False)
def get_detection_models():
    return load_model()


@st.cache_resource(show_spinner=False)
def get_ocr_engine():
    return load_ocr()


bookings = load_csv(BOOKING_PATH)
staff = load_csv(STAFF_PATH)

if bookings.empty or "registration_number" not in bookings.columns:
    st.error(f"Booking data is missing or has no registration_number column: {BOOKING_PATH.name}")
    st.stop()

bookings["_normalized"] = bookings["registration_number"].map(normalize_plate)

with st.sidebar:
    st.markdown("### Gate camera")
    source = st.radio("Video source", ["Sample video", "Upload a video", "Live camera"], label_visibility="collapsed")
    upload = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"]) if source == "Upload a video" else None
    live_duration = st.slider("Live scan duration (seconds)", 10, 120, 30, 10) if source == "Live camera" else None
    confidence = st.slider("Plate detection confidence", 0.03, 0.80, 0.10, 0.01)
    sample_every = st.select_slider(
        "Analyze a frame every",
        options=[0.5, 1.0, 2.0, 3.0],
        value=1.0,
        format_func=lambda value: f"{value:g} sec",
    )
    st.caption("Video scans analyze up to about 120 sampled frames. Live scans stop after the selected duration.")

metric_bookings, metric_advisors = st.columns(2)
metric_bookings.metric("Scheduled bookings", len(bookings))
advisor_count = staff["employee_name"].nunique() if "employee_name" in staff.columns else 0
metric_advisors.metric("Staff on roster", advisor_count)

st.markdown("<div class='section-label'>Arrival scan</div>", unsafe_allow_html=True)
selected_video: Path | str | int | None = None
if source == "Sample video":
    selected_video = VIDEO_PATH if VIDEO_PATH.exists() else None
    if selected_video is None:
        st.error(f"Sample video not found: {VIDEO_PATH}")
elif upload is not None:
    suffix = Path(upload.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as video_temp:
        video_temp.write(upload.getbuffer())
        selected_video = Path(video_temp.name)
elif source == "Live camera":
    st.caption("Your browser will ask for webcam permission. Recording stops automatically after the selected duration.")
    webcam_result = _WEBCAM(
        data={"duration": live_duration},
        key="gatevision-webcam",
        on_recording_change=lambda: None,
    )
    webcam_recording = getattr(webcam_result, "recording", None)
    if webcam_recording and webcam_recording.get("base64"):
        suffix = ".webm" if "webm" in webcam_recording.get("mime", "") else ".mp4"
        if st.session_state.get("webcam_recording_payload") != webcam_recording["base64"]:
            decoded = base64.b64decode(webcam_recording["base64"])
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as video_temp:
                video_temp.write(decoded)
                st.session_state["webcam_video_path"] = video_temp.name
            st.session_state["webcam_recording_payload"] = webcam_recording["base64"]
    selected_video = st.session_state.get("webcam_video_path")

if selected_video is not None:
    if source == "Live camera":
        st.info(
            f"Browser webcam recording · maximum duration {live_duration} seconds."
        )
    else:
        with st.expander("Input video", expanded=False):
            st.video(str(selected_video), alt="Gate arrival video")

    scan_button_label = "Scan live camera" if source == "Live camera" else "Scan gate video"
    if st.button(scan_button_label, type="primary", width="stretch", icon=":material/search:"):
        st.session_state.pop("scan_results", None)
        scan_status = None
        scan_progress = st.progress(0, text="Preparing models…")
        try:
            with st.status("Preparing detection and OCR models…", expanded=True) as scan_status:
                scan_progress.progress(0.05, text="Loading detection models…")
                scan_status.update(label="Loading number-plate and vehicle detectors…")
                detection_models = get_detection_models()
                scan_progress.progress(0.15, text="Loading OCR model…")
                scan_status.update(label="Loading PaddleOCR text recognition…")
                ocr_engine = get_ocr_engine()
                scan_progress.progress(0.20, text="Starting video scan…")
                scan_status.update(label="Scanning the selected video…")

                def update_progress(frames_done: int, frames_to_scan: int) -> None:
                    if frames_to_scan <= 0:
                        scan_progress.progress(
                            0.20,
                            text=f"Scanning video · {frames_done:,} sampled frames analyzed",
                        )
                        scan_status.update(label=f"Scanning video · {frames_done:,} sampled frames analyzed")
                        return
                    fraction = 0.20 + 0.80 * frames_done / max(1, frames_to_scan)
                    scan_progress.progress(
                        min(fraction, 1.0),
                        text=f"Analyzed {frames_done:,} of {frames_to_scan:,} sampled frames",
                    )
                    scan_status.update(
                        label=f"Scanning video · {frames_done:,} of {frames_to_scan:,} sampled frames"
                    )

                detections, _preview, frames_checked = analyze_video(
                    selected_video,
                    bookings,
                    confidence,
                    sample_every,
                    progress_callback=update_progress,
                    model_bundle=detection_models,
                    ocr_engine=ocr_engine,
                live_duration_seconds=None,
                )
                scan_status.update(label="Video scan complete", state="complete")
                scan_progress.progress(1.0, text=f"Scan complete · {frames_checked:,} sampled frames analyzed")
            detections = assign_walkin_staff(detections, staff)
            save_notifications(detections)
            delivery_issues = notify_assigned_advisors(detections)
            if delivery_issues:
                st.warning("Some advisor notifications need attention: " + " | ".join(delivery_issues))
            elif any(item.get("plate") and item.get("assigned_staff") for item in detections):
                st.success("Email arrival notifications sent to assigned advisors.")
            st.session_state["scan_results"] = detections
            st.session_state["frames_checked"] = frames_checked
            st.session_state["scan_time"] = datetime.now().astimezone().strftime("%d %b %Y · %I:%M %p")
        except Exception as error:
            if scan_status is not None:
                scan_status.update(label="Model loading or video scan failed", state="error", expanded=True)
            scan_progress.empty()
            help_text = (
                " Keep the computer online for the first run so PaddleOCR can download its English "
                "recognition weights, then retry."
                if "PaddleOCR" in str(error)
                else ""
            )
            st.error(f"Scan failed: {error}{help_text}")

results = st.session_state.get("scan_results")
with st.expander("Advisor availability today", expanded=True):
    advisor_availability = get_advisor_availability(staff)
    if advisor_availability:
        availability_frame = pd.DataFrame([
            {
                "Advisor": advisor.get("employee_name", "Advisor"),
                "Slots used": f"{advisor['slots_used']} / 2",
                "Slots remaining": advisor["slots_remaining"],
                "Availability": "Available" if advisor["slots_remaining"] else "Full for today",
            }
            for advisor in advisor_availability
        ])
        st.dataframe(availability_frame, width="stretch", hide_index=True)
        if not any(advisor["slots_remaining"] for advisor in advisor_availability):
            st.warning("No advisors are available for today.")
    else:
        st.info("No advisors are listed in staff_details.csv.")

if results is None:
    st.info("Choose a sample, upload a clip, or connect a live camera to scan vehicle arrivals.", icon=":material/info:")
else:
    st.divider()
    st.markdown("<div class='section-label'>Scan results</div>", unsafe_allow_html=True)
    matched_count = sum(item.get("booking") is not None for item in results)
    walkin_count = sum(bool(item.get("plate")) and item.get("booking") is None for item in results)
    review_count = sum(not item.get("plate") for item in results)
    summary = st.columns(4)
    summary[0].metric("Unique vehicles", len(results))
    summary[1].metric("Bookings matched", matched_count)
    summary[2].metric("New walk-ins", walkin_count)
    summary[3].metric("Needs review", review_count)
    st.caption(
        f"Scanned {st.session_state.get('frames_checked', 0)} sampled frames · "
        f"{st.session_state.get('scan_time', '')}"
    )

    if not results:
        st.info("No readable number plates were found. Try a lower confidence or a shorter frame interval.")

    for item in results:
        booking = item.get("booking")
        with st.container(border=True):
            image_column, details_column = st.columns([1, 2.2], vertical_alignment="center")
            with image_column:
                if item.get("vehicle_image") is not None:
                    st.image(
                        cv2.cvtColor(item["vehicle_image"], cv2.COLOR_BGR2RGB),
                        caption="Vehicle at the gate",
                        alt="Vehicle image around the detected plate",
                        width="stretch",
                    )
                if item.get("crop") is not None:
                    st.image(
                        cv2.cvtColor(item["crop"], cv2.COLOR_BGR2RGB),
                        caption="Detected number plate",
                        alt="Number plate crop",
                        width="stretch",
                    )

            with details_column:
                if booking:
                    st.success("BOOKING FOUND · ADVISOR ALERT", icon=":material/event_available:")
                    st.subheader(item["plate"])
                    customer, appointment, service, advisor = st.columns(4)
                    customer.markdown(f"**Customer**\n\n{booking.get('customer_name', '—')}")
                    appointment.markdown(f"**Booking time**\n\n{booking.get('appointment_time', '—')}")
                    service.markdown(f"**Service needed**\n\n{booking.get('service_type', '—')}")
                    assigned_advisor = item.get("assigned_staff") or {}
                    advisor.markdown(
                        f"**Service advisor**\n\n{assigned_advisor.get('employee_name') or item.get('assignment_message', booking.get('service_advisor', '—'))}"
                    )
                    st.markdown(f"**Vehicle:** {booking.get('vehicle_model', '—')}")
                    st.caption(booking.get("service_reason", ""))
                    if item.get("ocr_corrected"):
                        st.caption("Plate confirmed against the booking using multiple PaddleOCR reads.")
                elif item.get("plate"):
                    st.warning("NEW WALK-IN DETECTED", icon=":material/directions_car:")
                    st.subheader(item["plate"])
                    st.markdown("No booking matched this registration.")
                    assigned = item.get("assigned_staff") or {}
                    if assigned:
                        st.markdown(f"**Please attend:** {assigned.get('employee_name', '—')}")
                        st.caption(
                            f"{assigned.get('designation', 'Staff')} · "
                            f"{assigned.get('specialization', 'General service')} · "
                            f"{assigned.get('phone_number', 'No phone listed')}"
                        )
                    else:
                        st.error(item.get("assignment_message", "No advisors are available for today."))
                else:
                    st.info("PLATE DETECTED · REVIEW REQUIRED", icon=":material/manage_search:")
                    st.markdown("Registration text needs a staff review.")

                if item.get("raw_ocr"):
                    st.caption(f"PaddleOCR reads: `{item['raw_ocr']}` · Detector confidence: {item.get('confidence', 0):.0%}")

with st.expander("Staff roster"):
    if staff.empty:
        st.caption("No staff roster found.")
    else:
        visible_columns = [
            column for column in ["employee_id", "employee_name", "designation", "specialization", "phone_number"]
            if column in staff.columns
        ]
        st.dataframe(staff[visible_columns], width="stretch", hide_index=True)

