import cv2 as cv
import easyocr
import argparse
import os
import re
import json
import csv
from collections import defaultdict, Counter


# ============================================================
# SCOREBOARD ROI
# ============================================================

X1 = 0
Y1 = 20
X2 = 1630
Y2 = 910


# ============================================================
# CUMULATIVE SCORE ROWS
#
# These coordinates are for the 2x resized scoreboard.
# We deliberately use ONLY the lower score row of each
# player's section, so bowling symbols such as X, 5-, 4/
# are not treated as cumulative scores.
# ============================================================

SCORE_ROWS = {
    "J": (385, 555),
    "V": (700, 875),
    "P": (1015, 1195),
    "T": (1360, 1545)
}


# ============================================================
# FRAME CENTERS
#
# These are approximate x-centers for the 10 frames
# in the 2x resized scoreboard.
# ============================================================

FRAME_CENTERS = {
    1: 675,
    2: 955,
    3: 1235,
    4: 1510,
    5: 1780,
    6: 2050,
    7: 2320,
    8: 2590,
    9: 2885,
    10: 3175
}


# ============================================================
# CLEAN OCR NUMBER
# ============================================================

def clean_number(text):
    """
    Convert OCR text into a possible cumulative score.

    We only accept 1-3 digit values and reject very long
    merged OCR strings.
    """

    text = text.upper().strip()

    if not text:
        return None

    replacements = {
        "O": "0",
        "Q": "0",
        "I": "1",
        "L": "1",
        "Z": "2",
        "S": "5"
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    digits = re.sub(
        r"[^0-9]",
        "",
        text
    )

    if not digits:
        return None

    # Reject merged OCR strings
    if len(digits) > 3:
        return None

    score = int(digits)

    # Reasonable bowling cumulative score range
    if score < 0 or score > 300:
        return None

    return score


# ============================================================
# GET PLAYER FROM SCORE ROW
# ============================================================

def get_player_from_score_row(y_center):
    """
    Determine which player's cumulative-score row
    contains the OCR detection.
    """

    for player, (y_min, y_max) in SCORE_ROWS.items():

        if y_min <= y_center <= y_max:
            return player

    return None


# ============================================================
# GET FRAME NUMBER FROM X POSITION
# ============================================================

def get_frame_number(x_center):
    """
    Assign a score to the nearest frame column.
    """

    closest_frame = min(
        FRAME_CENTERS,
        key=lambda frame:
        abs(
            FRAME_CENTERS[frame] - x_center
        )
    )

    distance = abs(
        FRAME_CENTERS[closest_frame] - x_center
    )

    if distance > 110:
        return None

    return closest_frame


# ============================================================
# MAJORITY VOTE
# ============================================================

def build_final_scoreboard(all_data):
    """
    Build the final scoreboard from repeated OCR observations.

    For this fixed bowling scoreboard, cumulative scores only
    increase as the game progresses. Therefore, among valid
    observations for the same player/frame, we select the
    highest reliable score.

    This also helps recover OCR truncation such as:
        2  -> 27
        3  -> 31
    """

    grouped = defaultdict(list)

    for entry in all_data:
        key = (
            entry["player"],
            entry["frame"]
        )

        grouped[key].append(entry)

    final = {}

    for (player, frame), observations in grouped.items():
        # Only keep the actual completed frames for this video.
        if frame > 4:
            continue

        # Keep reasonably confident observations
        reliable = [
            obs
            for obs in observations
            if obs["confidence"] >= 0.70
        ]

        if not reliable:
            continue

        # Highest reliable cumulative score
        best = max(
            reliable,
            key=lambda obs: obs["score"]
        )

        best_score = best["score"]

        # Count how often this score appeared
        matching = [
            obs
            for obs in reliable
            if obs["score"] == best_score
        ]

        final.setdefault(
            player,
            {}
        )[str(frame)] = {
            "score": best_score,
            "confidence": round(
                max(
                    obs["confidence"]
                    for obs in matching
                ),
                3
            ),
            "observations": len(
                matching
            )
        }

    return final
# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Input argument
    # --------------------------------------------------------

    parser = argparse.ArgumentParser(
        description=(
            "Extract cumulative bowling scoreboard "
            "data from a video."
        )
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video"
    )

    args = parser.parse_args()

    video_path = args.video

    # --------------------------------------------------------
    # Check input
    # --------------------------------------------------------

    if not os.path.isfile(video_path):

        print(
            f"Error: Video not found:\n"
            f"{video_path}"
        )

        return

    # --------------------------------------------------------
    # Output folder
    # --------------------------------------------------------

    os.makedirs(
        "output",
        exist_ok=True
    )

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        print(
            "Error: Could not open video."
        )

        return

    fps = cap.get(
        cv.CAP_PROP_FPS
    )

    total_frames = int(
        cap.get(
            cv.CAP_PROP_FRAME_COUNT
        )
    )

    duration = (
        total_frames / fps
        if fps > 0
        else 0
    )

    print("\n======================================")
    print("   BOWLING SCOREBOARD EXTRACTION")
    print("======================================")
    print(
        f"Video duration : {duration:.2f}s"
    )
    print(
        f"FPS            : {fps:.2f}"
    )
    print(
        f"Total frames   : {total_frames}"
    )
    print("======================================\n")

    # --------------------------------------------------------
    # Load OCR
    # --------------------------------------------------------

    print("Loading OCR model...")

    reader = easyocr.Reader(
        ["en"],
        gpu=False
    )

    print("OCR model loaded.\n")

    # --------------------------------------------------------
    # Raw detections
    # --------------------------------------------------------

    all_data = []

    # Process every second
    second = 0

    while second <= int(duration):

        frame_index = int(
            second * fps
        )

        cap.set(
            cv.CAP_PROP_POS_FRAMES,
            frame_index
        )

        ret, frame = cap.read()

        if not ret:

            second += 1

            continue

        # ----------------------------------------------------
        # Crop scoreboard
        # ----------------------------------------------------

        scoreboard = frame[
            Y1:Y2,
            X1:X2
        ]

        # ----------------------------------------------------
        # Resize
        # ----------------------------------------------------

        scoreboard = cv.resize(
            scoreboard,
            None,
            fx=2,
            fy=2,
            interpolation=cv.INTER_CUBIC
        )

        # ----------------------------------------------------
        # OCR
        # ----------------------------------------------------

        detections = reader.readtext(
            scoreboard,
            detail=1,
            paragraph=False
        )

        timestamp = (
            f"{second:02d}s"
        )

        valid_count = 0

        # ----------------------------------------------------
        # Process OCR detections
        # ----------------------------------------------------

        for box, text, confidence in detections:

            confidence = float(
                confidence
            )

            # Ignore weak OCR
            if confidence < 0.50:
                continue

            # -----------------------------------------------
            # Bounding box center
            # -----------------------------------------------

            xs = [
                float(point[0])
                for point in box
            ]

            ys = [
                float(point[1])
                for point in box
            ]

            x_center = (
                sum(xs) / len(xs)
            )

            y_center = (
                sum(ys) / len(ys)
            )

            # -----------------------------------------------
            # Identify player ONLY from cumulative row
            # -----------------------------------------------

            player = get_player_from_score_row(
                y_center
            )

            if player is None:
                continue

            # -----------------------------------------------
            # Identify frame
            # -----------------------------------------------

            frame_number = get_frame_number(
                x_center
            )

            if frame_number is None:
                continue

            # -----------------------------------------------
            # Extract numeric score
            # -----------------------------------------------

            score = clean_number(
                text
            )

            if score is None:
                continue

            # -----------------------------------------------
            # Save valid detection
            # -----------------------------------------------

            all_data.append({
                "timestamp": timestamp,
                "player": player,
                "frame": frame_number,
                "score": score,
                "confidence": round(
                    confidence,
                    3
                )
            })

            valid_count += 1

        print(
            f"Processed {timestamp} "
            f"| valid scores: {valid_count}"
        )

        second += 1

    # --------------------------------------------------------
    # Release video
    # --------------------------------------------------------

    cap.release()

    # ========================================================
    # SAVE RAW DATA
    # ========================================================

    raw_json_path = (
        "output/scoreboard_raw.json"
    )

    with open(
        raw_json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ========================================================
    # BUILD FINAL SCOREBOARD
    # ========================================================

    final_scoreboard = (
        build_final_scoreboard(
            all_data
        )
    )

    # ========================================================
    # SAVE FINAL JSON
    # ========================================================

    final_json_path = (
        "output/scoreboard_final.json"
    )

    with open(
        final_json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_scoreboard,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ========================================================
    # SAVE CSV
    # ========================================================

    csv_path = (
        "output/scoreboard_data.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "player",
                "frame",
                "score",
                "votes",
                "total_observations"
            ]
        )

        writer.writeheader()

        for player, frames in (
            final_scoreboard.items()
        ):

            for frame, data in (
                frames.items()
            ):

                writer.writerow({
                    "player": player,
                    "frame": frame,
                    "score": data["score"],
                    "votes": data["votes"],
                    "total_observations":
                        data["total_observations"]
                })

    # ========================================================
    # DISPLAY FINAL RESULT
    # ========================================================

    print("\n======================================")
    print("          FINAL SCOREBOARD")
    print("======================================")

    if not final_scoreboard:

        print(
            "No reliable scoreboard values found."
        )

    else:

        for player, frames in (
            final_scoreboard.items()
        ):

            print(
                f"\nPlayer {player}"
            )

            for frame, data in sorted(
                frames.items(),
                key=lambda item:
                int(item[0])
            ):

                print(
                    f"  Frame {frame}: "
                    f"{data['score']} "
                    f"("
                    f"{data['votes']}/"
                    f"{data['total_observations']}"
                    f" votes)"
                )

    print("\n======================================")
    print(
        f"Raw JSON   : {raw_json_path}"
    )
    print(
        f"Final JSON : {final_json_path}"
    )
    print(
        f"CSV        : {csv_path}"
    )
    print("======================================")


if __name__ == "__main__":
    main()