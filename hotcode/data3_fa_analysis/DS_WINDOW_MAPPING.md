# DSxWy Window Mapping

## Rule
- Window length: 90s
- 3 phases per window: 30s + 30s + 30s
- Center point: phase start time
- Sliding average: n_avg=10, avg_stride=1 (preserve native temporal step)
- Segmentation: 4 GPUs (0,1,2,3)

## Executed/Queued Windows

| ID | Dataset | Biological/Event Meaning | Center (s) | Window (s) |
|---|---|---|---:|---|
| DS2W1 | DS2 | Heat #1 start | 75 | 30-120 |
| DS2W2 | DS2 | 50nM CPZ+Heat start | 450 | 405-495 |
| DS2W4 | DS2 | 100nM CPZ+Heat start | 1020 | 975-1065 |
| DS3W1 | DS3 | 150nM CPZ+Heat start | 260 | 215-305 |
| DS3W3 | DS3 | 200nM CPZ+Heat start | 774 | 729-819 |
| DS4W1 | DS4 | Heat #1 start | 120 | 75-165 |
| DS4W2 | DS4 | Cap + Heat start | 480 | 435-525 |
| DS4W3 | DS4 | Cap+CPZ+Heat start | 900 | 855-945 |
| DS4W4 | DS4 | First Capsaicin addition start | 360 | 315-405 |
| DS5W1 | DS5 | Histamine response onset | 120 | 75-165 |
| DS5W2 | DS5 | Histamine mid response | 480 | 435-525 |
| DS5W3 | DS5 | Washout transition start | 840 | 795-885 |
| DS6W1 | DS6 | Heat L1 onset | 87 | 42-132 |

## DS7 aliases (for reference)
- DS7 onset raw10ms run: equivalent to DS7 onset-focused window
- DS7 burst raw10ms run: equivalent to DS7 burst-focused window
