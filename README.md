`README.md` mein ye paste karo:

````markdown
# Bowling Scoreboard Data Extraction

Computer Vision solution to extract scoreboard data from a bowling video using OpenCV and OCR.

## Objective

The goal of this project is to process a video and extract scoreboard information from its frames.

## Approach

The system follows these steps:

1. Read the input video using OpenCV.
2. Sample frames from the video at regular intervals.
3. Extract the fixed scoreboard Region of Interest (ROI).
4. Resize the scoreboard region for better OCR readability.
5. Use EasyOCR to detect text and numbers.
6. Filter low-confidence OCR detections.
7. Use the position of detections to associate values with players and frames.
8. Use majority voting across multiple observations to reduce OCR noise.
9. Save the extracted scoreboard data as JSON and CSV.

## Technologies

- Python
- OpenCV
- EasyOCR
- NumPy

## Project Structure

```text
scoreboard_extraction/
│
├── main.py
├── input/
│   └── bowling_scoreboard.mp4
├── output/
│   ├── scoreboard_raw.json
│   ├── scoreboard_final.json
│   └── scoreboard_data.csv
├── requirements.txt
└── README.md
````

## Installation

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py --video input/bowling_scoreboard.mp4
```

## Output

The program generates:

* `scoreboard_raw.json` - raw validated OCR observations
* `scoreboard_final.json` - consolidated scoreboard values
* `scoreboard_data.csv` - extracted data in tabular format

## Sample Output

```text
FINAL SCOREBOARD

Player J
Frame 1: 15
Frame 2: 20
Frame 3: 2
Frame 4: 3

Player V
Frame 1: 8
Frame 2: 11
Frame 3: 19
Frame 4: 28
```

## Limitations

OCR accuracy can vary depending on frame quality, scoreboard graphics, and text visibility. The system uses repeated observations and confidence filtering to reduce individual OCR errors.

## Future Improvements

* More robust scoreboard localization for different video layouts
* Better handling of bowling roll symbols
* Temporal tracking of scoreboard changes
* Improved OCR preprocessing for difficult frames

````
