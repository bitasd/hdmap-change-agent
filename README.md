# HD Map Change Detection

Does the HD map still match the road? This project compares vehicle LiDAR against
[Argoverse 2](https://argoverse.github.io/user-guide/datasets/map_change_detection.html) HD maps
to measure how far lane lines and crosswalks are from where the map says, with a confidence score
for each, and (later) wraps it in an agent you can ask questions in plain English.

![Each map element: paint found, faint, missing, or not seen](docs/figures/10_element_status.png)

**First result:** on a Washington DC drive where a lane line was removed for a new bike lane, the
pipeline flags the removed line as *paint missing* (3 / 3 map elements of the labeled change), using
only LiDAR geometry and intensity, no training. Where paint is present, map elements are measured to
within a few cm, and a synthetic test (moving map elements by 10 - 50 cm on purpose) recovers the shift
within 5 cm for every element locked on its line. Projecting the map into the car's cameras confirms it:
the flagged lines lie on bare asphalt. Each element then gets a verdict and a confidence built from plain,
stated factors (how much of the line was seen, how bare the asphalt is, how sure the offset is); scored on
synthetic map shifts it gives 26 correct and 10 "uncertain" verdicts out of 36, with no confident wrong ones.

![HD map projected into the cameras](docs/figures/12_map_in_camera.png)

**Step-by-step walkthrough with figures: [docs/walkthrough.md](docs/walkthrough.md)**

Status and plan: [ROADMAP.md](ROADMAP.md). So far: LiDAR in the map frame, ground segmentation,
lane-paint extraction, per-element deviation + status, a verdict + confidence per element
(*matches* / *moved* / *paint missing* / *uncertain*), and a first evaluation on 9 unseen drives.
Next: crosswalk rules that respect what the map means, then fresh held-out drives.

**Evaluation on 9 unseen drives (3 cities):** every changed drive raises an alarm (recall 1.00), but so does
every unchanged one (precision 0.56). The measurement itself generalizes (0 wrong verdicts in 468 synthetic
tests); 10 of 12 false alarms are crosswalks, because HD maps store unmarked crosswalks and draw crosswalk
outlines loosely. Details and figures: [walkthrough steps 15-16](docs/walkthrough.md#15-evaluation-on-9-drives-the-method-has-never-seen).

Data: [Argoverse 2 TbV](https://argoverse.github.io/user-guide/datasets/map_change_detection.html).
Change labels from [johnwlambert/tbv](https://github.com/johnwlambert/tbv) (CC BY-NC-SA 4.0), used for evaluation only.
