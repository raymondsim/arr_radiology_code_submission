# Dataset Schema

The training recipe expects a JSON list where each item has:

```json
{
  "caption": "Overall study-level text used for the global contrastive loss.",
  "f_path": "relative/path/to/image.jpg",
  "observations": [
    {
      "obs_text": "Left basilar opacity is present.",
      "hard_negatives": ["Right basilar opacity is present."],
      "regions": [
        {
          "region_name": "Left Lung",
          "bbox": [x1, y1, x2, y2]
        }
      ]
    }
  ]
}
```

Notes:

- `caption` can be a full report, findings section, or another study-level description.
- `bbox` coordinates are expected in image pixel space after the preprocessing used during training.
- `hard_negatives` is optional but enables the hard-negative loss used in the radiology FG-CLIP variant.
- `observations` can be empty if only global training is desired.
