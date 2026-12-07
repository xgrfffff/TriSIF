# Meteosat–SIRTA Alignment

Build aligned sky-image and satellite sequences from preprocessed SIRTA JPGs and Meteosat SEVIRI Native files.

## Files

| File | Purpose |
| --- | --- |
| `build_alignment_sequences.py` | Match timestamps, crop satellite images, and save aligned sequences. |
| `eumetsat_alignment_utils.py` | Parse filenames, read sky images, and define station and channel settings. |
| `requirements.txt` | Python dependencies. |

## Setup

Use Python 3.10 or later. Run the following commands from this directory:

```bash
python -m pip install -r requirements.txt
```

## Input

Place satellite files directly under the input root and sky images in date folders:

```text
input_root/
├── MSG4-SEVI-MSG15-0100-NA-20230701080000.000000000Z-NA.nat
├── ...
└── 20230701/
    ├── 20230701080000.jpg
    ├── 20230701081000.jpg
    └── ...
```

- Sky filenames must start with `YYYYMMDDhhmmss`. Images must already be corrected/cropped as needed and have consistent dimensions.
- Native filenames must match `MSG4-SEVI-MSG15-0100-NA-*.nat`. Both `IR_108` and `HRV` channels are required.
- Sky filename timestamps must use **UTC** and match the requested times exactly. Satellite matching uses Satpy channel metadata, not the timestamp in the satellite filename.
- For a target time `t`, select the latest scan with `t - 5 minutes < end_time <= t` by default. A scan ending exactly at `t` is accepted; one ending exactly five minutes earlier or after `t` is excluded. `--satellite-slot-minutes` changes this lookback duration.
- The scan end is the later of the `IR_108` and `HRV` metadata `end_time` values, ensuring both channels have completed scanning. The scan start is the earlier channel `start_time`. Metadata times are treated as UTC; timezone-aware values are converted to UTC.
- All native files under the input root are indexed once by their metadata end times without computing pixel arrays. Keep preceding-day files available for targets near midnight; the satellite filename date does not restrict matching.

## Run

Replace the input path and dates with your own:

```bash
python build_alignment_sequences.py \
  --data-root "/path/to/input_root" \
  --dates 20230701 20230702 \
  --window-minutes 120 \
  --sky-step-minutes 10 \
  --satellite-step-minutes 10 \
  --window-stride-minutes 10 \
  --output-dir "outputs/aligned_sequences"
```

This creates 120-minute windows with 12 sky frames and 12 satellite frames per sample. Windows with missing frames are excluded. Each NPZ contains RGB sky images, IR/HRV crops, timestamps, and source filenames. A summary is saved to `outputs/alignment_summary.json`.

Timestamp fields in each NPZ:

| Field | Meaning |
| --- | --- |
| `sky_image_time` | Exact UTC ground-image timestamps. |
| `satellite_target_time` | Requested satellite sampling timestamps. |
| `satellite_time` / `satellite_end_time` | Actual scan end times used for matching (the later channel end). |
| `satellite_start_time` | Actual scan start times (the earlier channel start). |
| `satellite_slot_minutes` | Maximum lookback duration; the lower boundary is excluded. |
| `satellite_time_reference` | `scan_end_time`. |

`satellite_time` now represents scan end rather than the previous IR scan start. Regenerate existing aligned NPZ files to apply the new rule. Image arrays retain their existing shapes and names.

Use `python build_alignment_sequences.py --help` for additional options. This step does not download data or generate irradiance labels or sun masks.
