from __future__ import annotations

import cv2
import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best (4).pt"
VEHICLE_MODEL_PATH = ROOT / "models" / "yolov8n.pt"
BOOKING_PATH = ROOT / "booking_details.csv"
STAFF_PATH = ROOT / "staff_details.csv"
VIDEO_PATH = ROOT / "videos" / "video1.mp4"
NOTIFICATIONS_PATH = ROOT / "gate_notifications.csv"
os.environ.setdefault("PADDLE_HOME", str(ROOT / ".paddle"))
os.environ.setdefault("PADDLE_OCR_BASE_DIR", str(ROOT / ".paddleocr"))

os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / ".paddlex_cache"))


PLATE_PATTERN = re.compile(r"([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{1,4})")
CONFUSABLES = {
    "0": "O", "O": "0",
    "1": "I", "I": "1",
    "2": "Z", "Z": "2",
    "5": "S", "S": "5",
    "6": "G", "G": "6",
    "8": "B", "B": "8",
}

@lru_cache(maxsize=1)
def load_model():
    from ultralytics import YOLO

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'Plate model not found: {MODEL_PATH}')
    plate_model = YOLO(str(MODEL_PATH))
    vehicle_model = YOLO(str(VEHICLE_MODEL_PATH)) if VEHICLE_MODEL_PATH.exists() else None
    return (plate_model, vehicle_model)

@lru_cache(maxsize=1)
def load_ocr():
    try:
        from paddleocr import PaddleOCR
        return PaddleOCR(lang='en', use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False, device='cpu')
    except Exception as exc:
        raise RuntimeError(
            'PaddleOCR could not start: '
            f'{exc}. Check that PaddlePaddle and PaddleOCR are installed in the active venv. '
            'If this is the first run, allow internet access so PaddleOCR can download its model weights.'
        ) from exc

def normalize_plate(value: str) -> str:
    return re.sub('[^A-Z0-9]', '', str(value).upper())

def plate_edit_cost(observed: str, expected: str) -> float:
    """Weighted edit distance; OCR confusions cost less than unrelated changes."""
    rows, cols = (len(observed) + 1, len(expected) + 1)
    dp = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = float(i)
    for j in range(cols):
        dp[0][j] = float(j)
    for i in range(1, rows):
        for j in range(1, cols):
            a, b = (observed[i - 1], expected[j - 1])
            substitution = 0.0 if a == b else 0.25 if CONFUSABLES.get(a) == b else 1.0
            dp[i][j] = min(dp[i - 1][j] + 1.0, dp[i][j - 1] + 1.0, dp[i - 1][j - 1] + substitution)
    return dp[-1][-1]

def clean_indian_plate(text: str) -> str | None:
    """Extract and display a plausible Indian registration."""
    value = normalize_plate(text)
    match = PLATE_PATTERN.search(value)
    if not match:
        return None
    state, district, series, number = match.groups()
    return f'{state} {district.zfill(2)} {series} {number}'

def resolve_ocr(reads: list[str], bookings: pd.DataFrame) -> tuple[str | None, str | None, bool]:
    """Resolve all reads collected from one tracked plate across video frames."""
    unique_reads = list(dict.fromkeys(reads))
    raw_summary = ' | '.join(unique_reads[:12])
    if len(unique_reads) > 12:
        raw_summary += ' | …'
    compact_reads = []
    for raw in reads:
        compact = normalize_plate(raw)
        if compact:
            compact_reads.append(compact)
    exact_votes = Counter((value for value in compact_reads if value in set(bookings['_normalized'].tolist())))
    if exact_votes:
        ranked = exact_votes.most_common()
        runner_up = ranked[1][1] if len(ranked) > 1 else 0
        if ranked[0][1] >= 2 and ranked[0][1] > runner_up:
            return (clean_indian_plate(ranked[0][0]), raw_summary, False)
    weighted_votes: Counter = Counter()
    for compact in compact_reads:
        if len(compact) < 8 or len(compact) > 11:
            continue
        scored = []
        for _, row in bookings.iterrows():
            target = row['_normalized']
            cost = plate_edit_cost(compact, target)
            scored.append((cost, target))
        scored.sort()
        if scored and scored[0][0] <= 1.25 and (len(scored) == 1 or scored[1][0] - scored[0][0] >= 0.5):
            weighted_votes[scored[0][1]] += 1
    if weighted_votes:
        ranked = weighted_votes.most_common()
        target, votes = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0
        if votes >= 2 and votes > runner_up:
            shown = clean_indian_plate(target)
            return (shown, raw_summary, True)
    strict_counts = Counter((normalize_plate(cleaned) for raw in reads if (cleaned := clean_indian_plate(raw)) is not None))
    if strict_counts:
        ranked = strict_counts.most_common()
        target, votes = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0
        if votes >= 2 and votes > runner_up:
            return (clean_indian_plate(target), raw_summary, False)
    return (None, raw_summary, False)

def associate_plate_track(tracks: list[dict], xyxy: tuple[int, int, int, int], frame_index: int, fps: float):
    """Associate a plate box with the closest recent box for the same moving car."""
    x1, y1, x2, y2 = xyxy
    width, height = (x2 - x1, y2 - y1)
    cx, cy = ((x1 + x2) / 2, (y1 + y2) / 2)
    best_track, best_distance = (None, float('inf'))
    max_gap = max(1, int(fps * 3.0))
    for track in tracks:
        gap = frame_index - track['last_frame']
        if gap < 0 or gap > max_gap:
            continue
        tx1, ty1, tx2, ty2 = track['last_box']
        tw, th = (tx2 - tx1, ty2 - ty1)
        if min(width, tw) <= 0 or min(height, th) <= 0:
            continue
        if gap == 0:
            intersection_w = max(0, min(x2, tx2) - max(x1, tx1))
            intersection_h = max(0, min(y2, ty2) - max(y1, ty1))
            intersection = intersection_w * intersection_h
            union = width * height + tw * th - intersection
            if union == 0 or intersection / union < 0.3:
                continue
        ratio_similarity = max(width / tw, tw / width)
        shape_similarity = max(width / height / (tw / th), tw / th / (width / height))
        if ratio_similarity > 2.5 or shape_similarity > 1.8:
            continue
        tcx, tcy = ((tx1 + tx2) / 2, (ty1 + ty2) / 2)
        dx_limit = max(220.0, max(width, tw) * 3.0)
        dy_limit = max(110.0, max(height, th) * 3.0)
        dx, dy = (abs(cx - tcx), abs(cy - tcy))
        if dx > dx_limit or dy > dy_limit:
            continue
        distance = dx / dx_limit + dy / dy_limit + gap / max_gap * 0.15
        if distance < best_distance:
            best_track, best_distance = (track, distance)
    return best_track

def read_ocr(ocr_engine, image) -> list[str]:
    """Read a plate crop with PaddleOCR over a few contrast-enhanced variants."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    variants = [cv2.cvtColor(enlarged, cv2.COLOR_GRAY2BGR)]
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(enlarged)
    variants.append(cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR))
    thresholded = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    variants.append(cv2.cvtColor(thresholded, cv2.COLOR_GRAY2BGR))
    reads = []
    for variant in variants:
        for result in ocr_engine.predict(input=variant):
            payload = result.json
            if isinstance(payload, str):
                payload = json.loads(payload)
            payload = payload.get('res', payload) if isinstance(payload, dict) else {}
            texts = payload.get('rec_texts', [])
            scores = payload.get('rec_scores', [])
            boxes = payload.get('rec_boxes', [])
            entries = []
            for index, text in enumerate(texts):
                confidence = float(scores[index]) if index < len(scores) else 1.0
                if str(text).strip() and confidence >= 0.25:
                    x = float(boxes[index][0]) if index < len(boxes) else float(index)
                    entries.append((x, str(text).strip()))
                    reads.append(str(text).strip())
            if entries:
                reads.append(''.join((text for _, text in sorted(entries))))
                # The original enlarged crop is usually enough. Keep the enhanced variants
                # as fallbacks instead of running OCR three times for every clear plate.
                break
        if reads:
            break
    return reads

def lookup_booking(plate: str, bookings: pd.DataFrame) -> dict | None:
    normalized = normalize_plate(plate)
    matches = bookings[bookings['_normalized'].eq(normalized)]
    return None if matches.empty else matches.iloc[0].to_dict()

def analyze_video(
    video_file,
    bookings: pd.DataFrame,
    confidence: float,
    sample_every: float,
    progress_callback=None,
    model_bundle=None,
    ocr_engine=None,
    live_duration_seconds: int | None = None,
):
    model, vehicle_model = model_bundle if model_bundle is not None else load_model()
    ocr_engine = ocr_engine if ocr_engine is not None else load_ocr()
    capture_source = video_file if isinstance(video_file, int) else str(video_file)
    capture = cv2.VideoCapture(capture_source)
    if not capture.isOpened():
        raise RuntimeError('Could not open the selected video.')
    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    total = 0 if live_duration_seconds is not None else int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, round(fps * sample_every))
    max_sampled_frames = 120
    if live_duration_seconds is not None:
        stride = max(stride, math.ceil(fps * live_duration_seconds / max_sampled_frames))
        total_samples = min(max_sampled_frames, math.ceil(live_duration_seconds * fps / stride))
        live_deadline = time.monotonic() + live_duration_seconds
    else:
        live_deadline = None
    if total > 0:
        stride = max(stride, math.ceil(total / max_sampled_frames))
        total_samples = math.ceil(total / stride)
    elif live_duration_seconds is None:
        total_samples = 0
    frame_index = 0
    tracks: list[dict] = []
    preview = None
    checked = 0
    try:
        while (live_deadline is None or time.monotonic() < live_deadline) and (total <= 0 or frame_index < total):
            
            ok = capture.grab()
            if not ok:
                break
            if frame_index % stride == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                checked += 1
                result = model.predict(frame, conf=confidence, imgsz=960, verbose=False)[0]
                boxes = result.boxes
                car_boxes = None
                if vehicle_model is not None:
                    vehicle_result = vehicle_model.predict(frame, classes=[2], conf=0.25, imgsz=640, verbose=False)[0]
                    car_boxes = [] if vehicle_result.boxes is None else [tuple(map(int, b.xyxy[0].tolist())) for b in vehicle_result.boxes]
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        plate_w, plate_h = (x2 - x1, y2 - y1)
                        if plate_w <= 0 or plate_h <= 0:
                            continue
                        frame_h, frame_w = frame.shape[:2]
                        ratio = plate_w / plate_h
                        if x1 <= 2 or y1 <= 2 or x2 >= frame_w - 2 or (y2 >= frame_h - 2) or (ratio < 2.2) or (ratio > 6.5) or (plate_w < 35) or (plate_h < 10) or (plate_w > frame_w * 0.4) or (plate_h > frame_h * 0.12):
                            continue
                        if car_boxes is not None:
                            center_x, center_y = ((x1 + x2) / 2, (y1 + y2) / 2)
                            if not any((center_x >= cx1 and center_x <= cx2 and (center_y >= cy1) and (center_y <= cy2) for cx1, cy1, cx2, cy2 in car_boxes)):
                                continue
                        h, w = frame.shape[:2]
                        x1, x2 = (max(0, x1), min(w, x2))
                        y1, y2 = (max(0, y1), min(h, y2))
                        crop = frame[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue
                        try:
                            reads = read_ocr(ocr_engine, crop)
                        except Exception as exc:
                            raise RuntimeError(
                                'PaddleOCR failed while reading a detected plate: '
                                f'{exc}. Check internet access for first-run model downloads and '
                                'confirm the .paddlex model cache is writable.'
                            ) from exc
                        score = float(box.conf[0].item())
                        sharpness = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                        quality = score * min(1.0, sharpness / 300.0)
                        current_box = (x1, y1, x2, y2)
                        track = associate_plate_track(tracks, current_box, frame_index, fps)
                        if track is None:
                            track = {'observations': [], 'last_box': current_box, 'last_frame': frame_index, 'quality': -1.0, 'locations': []}
                            tracks.append(track)
                        track['observations'].append({'frame': frame_index, 'reads': reads})
                        track['locations'].append((frame_index, current_box))
                        track['last_box'] = current_box
                        track['last_frame'] = frame_index
                        if quality > track['quality']:
                            track.update({
                                'quality': quality,
                                'confidence': score,
                                'frame': frame_index,
                                'crop': crop.copy(),
                                'vehicle_image': crop_vehicle_context(frame, current_box, car_boxes),
                            })
                        if preview is None:
                            preview = frame.copy()
                if progress_callback:
                    progress_callback(checked, total_samples)
            frame_index += 1
    finally:
        capture.release()
    results_by_plate: dict[str, dict] = {}
    unreadable_tracks = []
    for track in tracks:
        observations = track['observations']
        all_reads = [text for observation in observations for text in observation['reads']]
        plate, raw, corrected = resolve_ocr(all_reads, bookings)
        item = {
            'plate': plate,
            'raw_ocr': raw,
            'ocr_corrected': corrected,
            'confidence': track.get('confidence', 0.0),
            'quality': track['quality'],
            'frame': track.get('frame', 0),
            'crop': track.get('crop'),
            'vehicle_image': track.get('vehicle_image'),
            'booking': lookup_booking(plate, bookings) if plate else None,
            'frames_seen': len({observation['frame'] for observation in observations}),
            'ocr_reads': all_reads,
            'locations': track['locations'],
        }
        if not plate:
            unreadable_tracks.append(item)
            continue
        key = normalize_plate(plate)
        current = results_by_plate.get(key)
        if current is None or item['quality'] > current['quality']:
            results_by_plate[key] = item
    results = list(results_by_plate.values())
    confirmed_bookings = [item for item in results if item['booking'] is not None]
    filtered_results = []
    for item in results:
        if item['booking'] is None and item['plate']:
            duplicate_of_booking = False
            for booked in confirmed_bookings:
                target = normalize_plate(booked['plate'])
                raw_near_match = any((plate_edit_cost(normalize_plate(text), target) <= 4.0 for text in item['ocr_reads'] if 8 <= len(normalize_plate(text)) <= 11))
                if not raw_near_match:
                    continue
                for frame_a, box_a in item['locations']:
                    ax1, ay1, ax2, ay2 = box_a
                    acx, acy = ((ax1 + ax2) / 2, (ay1 + ay2) / 2)
                    aw, ah = (ax2 - ax1, ay2 - ay1)
                    for frame_b, box_b in booked['locations']:
                        if abs(frame_a - frame_b) > max(1, int(fps * 0.75)):
                            continue
                        bx1, by1, bx2, by2 = box_b
                        bcx, bcy = ((bx1 + bx2) / 2, (by1 + by2) / 2)
                        if abs(acx - bcx) <= max(45, min(aw, bx2 - bx1) * 0.8) and abs(acy - bcy) <= max(30, min(ah, by2 - by1) * 1.2):
                            duplicate_of_booking = True
                            break
                    if duplicate_of_booking:
                        break
                if duplicate_of_booking:
                    break
            if duplicate_of_booking:
                continue
        filtered_results.append(item)
    results = filtered_results
    for item in sorted(unreadable_tracks, key=lambda x: x['quality'], reverse=True):
        if len(results) >= 3:
            break
        if item['crop'] is not None:
            results.append(item)
    return (results, preview, checked)

def save_notifications(records: list[dict]) -> None:
    if not records:
        return
    rows = []
    now = datetime.now().astimezone().isoformat(timespec='seconds')
    for item in records:
        if not item.get('plate'):
            continue
        booking = item['booking']
        assigned = item.get('assigned_staff') or {}
        advisor = str(assigned.get('employee_name', '')) or (str(booking.get('service_advisor', '')) if booking else '')
        if not assigned:
            message = 'No advisors are available for today.'
            status = 'NO ADVISOR AVAILABLE TODAY'
        elif booking:
            message = f"Vehicle {item['plate']} for {booking.get('customer_name', 'customer')} has arrived at the gate."
            status = 'BOOKING FOUND'
        else:
            message = f"New walk-in {item['plate']} detected. Please attend the customer at the gate."
            status = 'NEW WALK-IN - STAFF ASSIGNED'
        rows.append({
            'detected_at': now,
            'registration_number': item['plate'],
            'status': status,
            'customer_name': booking.get('customer_name', '') if booking else '',
            'service_advisor': advisor,
            'assigned_employee_id': assigned.get('employee_id', ''),
            'assigned_phone_number': assigned.get('phone_number', ''),
            'notification': message,
        })
    if not rows:
        return
    new_events = pd.DataFrame(rows)
    if NOTIFICATIONS_PATH.exists():
        previous_events = pd.read_csv(NOTIFICATIONS_PATH).fillna('')
        new_events = pd.concat([previous_events, new_events], ignore_index=True, sort=False)
    new_events.to_csv(NOTIFICATIONS_PATH, index=False)


def crop_vehicle_context(frame, plate_box, car_boxes=None):
    """Return the detected car, or a broad vehicle-context crop around its plate."""
    x1, y1, x2, y2 = plate_box
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    if car_boxes:
        matching_cars = [
            box for box in car_boxes
            if box[0] <= center_x <= box[2] and box[1] <= center_y <= box[3]
        ]
        if matching_cars:
            car_x1, car_y1, car_x2, car_y2 = min(
                matching_cars,
                key=lambda box: (box[2] - box[0]) * (box[3] - box[1]),
            )
            return frame[max(0, car_y1):min(frame.shape[0], car_y2),
                         max(0, car_x1):min(frame.shape[1], car_x2)].copy()

    plate_w, plate_h = x2 - x1, y2 - y1
    frame_h, frame_w = frame.shape[:2]
    left = max(0, int(x1 - plate_w * 4.5))
    right = min(frame_w, int(x2 + plate_w * 4.5))
    top = max(0, int(y1 - plate_h * 6.0))
    bottom = min(frame_h, int(y2 + plate_h * 6.0))
    return frame[top:bottom, left:right].copy()


def _advisor_rows(staff: pd.DataFrame) -> list[dict]:
    if staff.empty:
        return []
    advisor_mask = staff.get('designation', pd.Series('', index=staff.index)).astype(str).str.contains('advisor', case=False)
    return (staff[advisor_mask] if advisor_mask.any() else staff).to_dict('records')


def _advisor_key(advisor: dict) -> str:
    return str(advisor.get('employee_id') or advisor.get('employee_name') or '').strip().casefold()


def get_advisor_availability(staff: pd.DataFrame, now: datetime | None = None) -> list[dict]:
    """Return today's arrivals and remaining two-slot capacity for each advisor."""
    advisors = _advisor_rows(staff)
    now = now or datetime.now().astimezone()
    counts = {_advisor_key(advisor): 0 for advisor in advisors}
    if NOTIFICATIONS_PATH.exists():
        events = pd.read_csv(NOTIFICATIONS_PATH).fillna('')
        if 'detected_at' in events.columns:
            detected_dates = (
                pd.to_datetime(events['detected_at'], errors='coerce', utc=True)
                .dt.tz_convert(now.tzinfo)
                .dt.date
            )
            todays_events = events[detected_dates == now.date()]
            for _, event in todays_events.iterrows():
                identifier = str(event.get('assigned_employee_id', '') or '').strip().casefold()
                name = str(event.get('service_advisor', '') or '').strip().casefold()
                key = identifier if identifier in counts else next(
                    (_advisor_key(advisor) for advisor in advisors
                     if str(advisor.get('employee_name', '')).strip().casefold() == name),
                    '',
                )
                if key in counts:
                    counts[key] += 1
    return [
        {**advisor, 'slots_used': counts[_advisor_key(advisor)], 'slots_remaining': max(0, 2 - counts[_advisor_key(advisor)])}
        for advisor in advisors
    ]


def assign_walkin_staff(records: list[dict], staff: pd.DataFrame) -> list[dict]:
    """Assign arrivals to advisors with fewer than two recorded arrivals today."""
    availability = get_advisor_availability(staff)
    if not availability:
        for item in records:
            if item.get('plate'):
                item['assigned_staff'] = None
                item['assignment_message'] = 'No advisors are available for today.'
        return records

    counts = {_advisor_key(advisor): advisor['slots_used'] for advisor in availability}
    for item in records:
        if not item.get('plate'):
            continue
        booking = item.get('booking')
        preferred_name = str((booking or {}).get('service_advisor', '')).strip().casefold()
        preferred = next((advisor for advisor in availability
                          if str(advisor.get('employee_name', '')).strip().casefold() == preferred_name), None)
        candidates = [preferred] if preferred and counts[_advisor_key(preferred)] < 2 else []
        candidates += [advisor for advisor in availability
                       if advisor is not preferred and counts[_advisor_key(advisor)] < 2]
        advisor = min(candidates, key=lambda candidate: counts[_advisor_key(candidate)]) if candidates else None
        item['assigned_staff'] = advisor
        if advisor:
            counts[_advisor_key(advisor)] += 1
            item.pop('assignment_message', None)
        else:
            item['assignment_message'] = 'No advisors are available for today.'
    return records




