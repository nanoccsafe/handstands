# Keypoint labelling (Label Studio)

The pose-model bake-off (chainlink #16)
needs ground truth: frames a person has marked the athlete's joints on by hand,
so MediaPipe — and later Apple Vision and YOLO-pose — can be scored against a
human instead of against another model. This page is the whole loop: pick the
frames, label them, export, convert.

Label Studio runs in its own environment, never as a pipeline dependency; the
pipeline only reads the images and the JSON. RTMPose, which draws the
pre-labels, *is* a pipeline dependency (`rtmlib` + `onnxruntime`).

```
handstand.frame_sampler  ->  data/label_frames/*.jpg + manifest.csv
handstand.prelabel       ->  data/label_studio_prelabels.json + data/labels/review_queue.csv
Label Studio (separate)  ->  data/label_studio_export.json
handstand.labels import  ->  data/labels/keypoints.csv
```

## 1. Pick the frames

```bash
cd pipeline
uv run python -m handstand.frame_sampler --n 300
```

Writes `data/label_frames/<clip_id>_<frame_idx>.jpg` and
`data/label_frames/manifest.csv`:

| column | meaning |
| --- | --- |
| `image` | file name of the JPEG |
| `clip_id`, `frame_idx`, `t_ms` | which frame of which clip |
| `stratum` | `clean_no_trainer`, `clean_trainer` or `trainer_contact` |
| `skill` | the catalogue's skill for that clip |
| `trainer_present`, `trainer_contact` | per clip / per frame flags |
| `display_width`, `display_height` | the size of the JPEG, in pixels |

The JPEGs are decoded in **display orientation** (upright, as a person sees
them) with the same `frame_idx` the keypoint parquets use, so a hand-placed
point and a MediaPipe landmark of the same frame are in the same pixel
coordinates.

The sampler spreads its picks over the dataset on purpose:

* **Skill filter.** Only clips whose `skill` is one of `--skills` (default
  `line`) are used, and `walk` is never used. While the `skill` column of
  `catalogue.csv` is still empty (#64) *every* clip is used and the manifest
  says so: the `skill` column then reads `unlabelled`. Once you fill the column
  in, re-run and the filter switches itself on.
* **Strata.** 60 % clean frames from clips with no trainer, 25 % clean frames
  from clips with a trainer, 15 % frames the trainer is actually touching the
  athlete in. The last group is the hard case and the one the models are worst
  at, so it is a fifth of the sample.
* **Spread.** Clips are taken round-robin over session dates, and inside a clip
  the frames come from equal-width time bins, at most 4 per clip and never
  closer than 0.5 s.
* **Holds.** At least 70 % of the frames are an actual handstand (mean wrist y
  below mean ankle y); the rest are kick-ups and exits.

Useful flags: `--n`, `--seed` (the same seed always picks the same frames),
`--skills line press_up`, `--n-per-clip`, `--min-spacing-s`,
`--inverted-fraction`, `--out`.

The run prints what it did, and the numbers are worth reading before you start
labelling — in particular whether the skill filter was active:

```
wrote 300 of 300 requested frames from 76 clip(s) over 48 session(s) -> .../label_frames
  strata: clean_no_trainer=180/180 clean_trainer=75/75 trainer_contact=45/45
  inverted (hold): 271 of 300 (90.3 %), target 210
  skill filter: OFF, the catalogue carries no skills so every clip is used
```

300 frames is a couple of hours of careful work. If you want a quick pass first,
`--n 60` gives a sample with the same shape.

## 2. Pre-label the frames

Clicking 15 joints on 300 frames is a couple of hours of identical work, so an
agent does a first pass and you only fix what is wrong:

```bash
cd pipeline
uv run python -m handstand.prelabel
```

```
pre-labelled 300 frame(s) with RTMPose in 142s
  model: rtmpose-prelabel (balanced); wrote .../data/label_studio_prelabels.json
  found somebody in 281/300 (93.7 %)
  rotated pass won 157/300 (52.3 %); athlete reference used in 281
  19 frame(s) have a reference athlete that rejected every body RTMPose found
  (usually only the trainer was detected), so they are written with no pre-label
  at all; 19 frame(s) in total are left for the labeler
  281 frame(s) have a measurable disagreement; 1.0 joint(s) per frame left for the labeler
  review queue: .../data/labels/review_queue.csv (19 frame(s) with no pre-label first, then worst first)
```

On the full 300-frame sample that is **under three minutes** of compute for
4 213 pre-placed points. 19 of the 300 frames get no pre-label at all, on
purpose — see the limitation below — and the other 281 come back with 15 of 15
joints or very nearly.

Two files come out:

| file | what it is |
| --- | --- |
| `data/label_studio_prelabels.json` | one Label Studio task per image, each with a `predictions` entry holding the model's points |
| `data/labels/review_queue.csv` | the same frames in the order to work them: the ones with no pre-label first, then the doubtful ones worst-first |

Useful flags: `--mode lightweight|balanced|performance` (the RTMPose
detector/pose pair; `balanced` is the default), `--limit N` for a quick pass,
`--contact-sheet [N]` to draw the worst frames as one JPEG for a look before
importing anything, `--rotate`, `--image-base`, `--data`. The 0.3 score bar is a
constant, not a flag: it is the labelling rule above turned into a number, and a
run whose pre-labels were written at one bar and reviewed at another would be
comparing two different questions.

### Why RTMPose and not MediaPipe

The bake-off contestants are **MediaPipe** and **Apple Vision**. Drawing the
first-pass labels with a contestant would quietly bias the ground truth towards
it: the labeler corrects the *other* model's mistakes most, so the "human" labels
would end up measuring agreement with whoever drew them. RTMPose (a top-down
pose estimator on a YOLOX detector, trained on COCO-WholeBody) is a third,
independent model, so what you correct is a model's mistake rather than a
contestant's — and where RTMPose and a contestant disagree, the disagreement is
itself a reason to look at that frame first.

That last point is not theoretical on this sample: the median disagreement on
`clean_trainer` frames is several times the one on `clean_no_trainer`, and the
largest is over 4 body lengths — a foot placed a third of the image away from
where the other model put it. **Read the disagreement as "these two models do not
agree here", not as "this pre-label is wrong"**: on the frames that top the queue
it is often the *contestant* that has followed the trainer's leg, and the
pre-label itself is the good one. `6508f9b355bd_1`, the frame that was rank 1
before the athlete-matching fix below, is the clearest case — MediaPipe's athlete
has one ankle at the top of the frame and one at the bottom, and RTMPose's
pre-label is on the handstand next to it.

### What it does to each frame

* **Twice.** Once as displayed, once rotated 180°, and the pass with the higher
  mean keypoint score wins. The map-back is the same exact formula the MediaPipe
  runner uses, so both passes speak the frame's own pixels.
* **The athlete, not the trainer.** When RTMPose finds several people, the one
  whose **keypoints** agree with the MediaPipe athlete of the same frame
  (`keypoints/mediapipe_athlete/auto/`) is taken, so the two models are compared
  on the same body. Where the reference exists but nothing agrees with it, the
  frame gets **no** pre-label rather than the most confident body — except when
  the reference and a body simply read the picture the other way up, which is the
  orientation fallback below. Where there is no reference at all, the most
  confident body is taken instead and the frame is marked as having had no
  reference. **See the limitation below** — this is the one step that can pick
  the wrong person.
* **The 15 joints the config asks for.** RTMPose's COCO-WholeBody output is
  translated to MediaPipe's names; `foot_index` is COCO-WholeBody's `big_toe`.
  Its 68 face and 42 hand points are ignored.
* **Nothing below 0.3 is written.** A guessed point is worse than no point — the
  rule below asks for a missing point rather than a guess, and a low-scoring
  pre-label fights that. Those joints are exactly what `low_score_joints` lists
  for you to place. On this sample only 2 points in 4 213 fell below 0.3.

#### Picking the athlete is the weak step — and what it still gets wrong

The athlete is chosen by comparing *keypoints* against the MediaPipe athlete,
not bounding boxes. That choice is deliberate and it is not academic: two people
standing next to each other overlap in **both** directions, and a trainer
crouching beside a handstand can cover more of the athlete's bounding box than
the athlete's own thin, inverted skeleton does. On `6508f9b355bd_1` the
trainer's squat scores **0.41** IoU against the MediaPipe athlete's box while
the athlete's own skeleton scores **0.17**, so ranking by box picked the trainer
and pre-labelled the one person this config says not to label. Ranking on
keypoints cannot make that mistake — the trainer's feet are side by side on the
floor and the athlete's are 320 px apart — and it takes that frame from 1.67 body
lengths of error to 0.15.

It is still the weak step, and the honest numbers on the 300-frame sample are:

| rule | pre-labels on the wrong body |
| --- | --- |
| box overlap (the obvious rule) | **20/300 (6.7 %)** |
| keypoint agreement | 17/300 (5.7 %) |
| keypoint agreement **+ dropping frames the reference rejects | **0/300 (0.0 %)** |

Measured as "the pre-labelled nose is more than 0.6 body lengths from the
MediaPipe athlete's nose". Every one of the 20 original failures had a trainer in
the shot, against a base rate of 101/300 — so the rate is 3× the background, and
it was concentrated in exactly the `clean_trainer` and `trainer_contact` strata.

Most of the remainder was not a selection failure at all: in 14 of the 17 cases
RTMPose's YOLOX detector reported **only one person**, and that person was the
trainer. There was no choosing to do — the athlete had never been detected. That
is why a frame where the reference athlete exists and *every* detected body is far
from it now gets **no pre-label at all** rather than the most confident body: an
empty frame the labeler fills in beats a confident pre-label of the trainer that
they have to notice and delete. The 19 frames that ended up empty were exactly
the ones that were wrong, so the trade is 19 frames labelled by hand out of 300
in exchange for never handing over somebody else's joints. The run reports the
count on its `rejected` line.

#### The one exception: when the two models read the body the other way up

Keypoints are only worth comparing when both models read the body the same way
up, and MediaPipe's `auto` rotation used to read a handstand as a standing
person (#79). Then the distance between a candidate and the reference measures
the disagreement about **orientation**, not about which body is which, and
refusing on it is wrong (#78). So a disagreement does not refuse: the candidate
that is **inverted** while the reference reads it upright — and whose box
overlaps the reference's by more than 0.1 IoU — is taken instead. The direction
is the point: a candidate that *stands* while the reference is inverted is still
refused, because that is usually the trainer.

Which rule took a frame is the queue's `match_rule` column: `keypoint_gap` (the
reference's own joints agreed), `orientation_fallback` (the exception above), or
`none` (nobody was taken under any rule — no reference, or none that passed one;
`none` on a row that *does* have a pre-label means there was no reference to
match against). A row this run never touched leaves the cell empty.

Re-running the 19 frames against `keypoints/mediapipe_athlete/best/` with this
rule gave `data/label_studio_prelabels_fix78.json`: **11 of the 19 got a
pre-label** (6 by the ordinary keypoint rule now that #79 fixed the reference, 2
by the orientation fallback, 3 because `best` detects no athlete at all in that
frame and nothing contradicts the most confident body) and **8 are still
empty** — in every one of those the reference and the only body RTMPose found
read the picture the *same* way up but sat 0.4 to 1.5 body lengths apart, or the
body is upright against an inverted reference (the trainer). The three
`none`-with-a-pre-label rows are the ones worth a second look: with no reference
nobody can tell the athlete from the trainer.

Two further consequences for you as the labeler:

* A frame with **no** pre-label is not necessarily a frame the model failed on —
  it may be a frame where the reference refused every detection. Label it from
  scratch.
* **How to find them: they are the top of the review queue**, and their row lists
  all 15 joints in `low_score_joints` — a row that names every joint can only
  mean there is no pre-label. They are ranked first deliberately. A frame with no
  pre-label has no measurable disagreement, so ranking it by that number alone
  put all 19 at the bottom (ranks 282–300) with `max_disagreement` `0.0000` and
  nothing in the row to say why. They are at the top now because they are the
  frames with the most work on them — all 15 joints by hand — and the only case
  where the pre-label is *guaranteed* absent rather than merely doubtful.
* The remaining 281 frames are ordered by `max_disagreement`. Read that as "these
  two models do not agree here", not as "this pre-label is wrong": on the
  top-queue frames it is often the contestant that followed the trainer's leg.

### The rotated pass, and how often it wins

The rotated pass won **52 %** of the frames — less than you would guess from the
sampler, which says 271 of the 300 frames are an actual inverted hold. It wins
58 % of the holds and 3 % of the kick-ups. So RTMPose copes with a handstand
upright about as often as it does upside down, and the "inverted bodies are what
pose models are worst at" rule only half holds here. The run reports the count
either way, and the decision is made on the score rather than on the rule, so a
model change cannot quietly start feeding the labeler the wrong orientation.

### The review queue

The queue has two classes of frame, and the first one is not about a pre-label
being *wrong* but about there being none at all.

**Ranks 1 to 8 — no pre-label.** RTMPose found nobody, or the athlete reference
rejected every body it found. All 15 joints are yours to place by hand. These are
the frames with the most work on them and the only ones whose pre-label is
*guaranteed* absent, so they lead. Their row lists all 15 joints in
`low_score_joints`; a row that names every joint can only mean there is no
pre-label, which is how you spot one without needing a tenth column. (There were
19 of them before #78 re-ran those frames against `mediapipe_athlete/best`; the
other 11 now carry a pre-label and are ranked with everybody else.)

**Ranks 9 to 300 — a pre-label that may be wrong.** `max_disagreement` is the
largest distance between any two models' points for the same joint — RTMPose, the
MediaPipe athlete, and the Vision athlete when its selection exists — divided by
that frame's body length, so a tall and a short athlete are judged on the same
terms. `worst_joint` names that joint. Rows are sorted by that disagreement plus a
penalty for every joint RTMPose was unsure about, so a frame rises either because
two models put a joint in different places or because the pre-labels are missing
joints you have to find yourself. Read it as "these two models do not agree
here", **not** as "this pre-label is wrong" — see above.

The split is deliberate, and it was not the first attempt. Sorting purely by
`max_disagreement` put the 19 no-pre-label frames at ranks 282–300, because a
frame with no pose has no measurable disagreement and so scores zero — the exact
frames needing the most attention sorted last, with `max_disagreement` `0.0000`
and empty columns making them indistinguishable from a clean frame.

| column | meaning |
| --- | --- |
| `image`, `clip_id`, `frame_idx` | which frame |
| `stratum` | from the sampler manifest: `clean_no_trainer`, `clean_trainer`, `trainer_contact` |
| `max_disagreement` | worst joint gap, in body lengths; `0.0000` on a no-pre-label frame, which does not mean "they agree" but "there is nothing to compare" |
| `worst_joint` | which joint that gap was on; empty when there is no gap |
| `low_score_joints` | `;`-separated joints you must place: those RTMPose scored below 0.3, **or all 15 on a frame with no pre-label at all** |
| `rotated_used` | `true` when the rotated pass won |
| `match_rule` | which rule took this frame's body: `keypoint_gap`, `orientation_fallback` or `none` (no reference, or nobody passed one); **empty on the 281 rows the #78 re-run never looked at** |

The Vision athlete has only been generated for a couple of clips so far, so most
frames are scored on RTMPose against MediaPipe alone. That is not a problem: a
joint only one model measured has no gap to report and is skipped rather than
counted as a disagreement with nobody.

On the full sample the disagreement is **0.10 body lengths at the median** and
0.05 at the tenth percentile, with a 90th percentile of 1.2 — so most frames
agree closely and roughly a tenth disagree so badly that they are the queue's
whole reason for existing. The feet are where it happens: `left_foot_index` and
`right_foot_index` are the worst joint on 151 of the 300 frames, because in a
handstand the two feet are together, partly out of frame and often behind the
trainer, and a toe is the smallest thing either model is asked to find.

## 3. Install Label Studio

**Not a project dependency.** Do not `uv add label-studio`; it would pin a web
framework into the analysis pipeline. Either of these is fine:

```bash
# ephemeral, nothing installed: uv keeps it in its own cache
uv tool run --from label-studio label-studio start --port 8080 \
    --init --username me --password secret

# or a dedicated venv, which you keep between sessions
python3 -m venv ~/label-studio
~/label-studio/bin/pip install label-studio
~/label-studio/bin/label-studio start --port 8080 --init \
    --username me --password secret
```

`--init` creates the account if there is none yet (`--username` /
`--password` set it non-interactively; leave them out and Label Studio asks on
first start). Open <http://localhost:8080>.

## 4. Create the project

1. **Create Project**, name it e.g. `handstand-keypoints`.
2. Open **Settings → Labeling Interface** and paste the contents of
   [`tools/labeling/label_studio_config.xml`](../tools/labeling/label_studio_config.xml)
   (replacing the default one). It asks for 15 keypoints — `nose`, both
   shoulders, elbows, wrists, hips, knees, ankles and `foot_index` toes — using
   the exact joint names of `handstand.pose_mediapipe.JOINT_NAMES`, plus one
   `occluded_or_unsure` choice per image.
3. **Import** → *Import pre-annotations* (or drag the file in / use the API
   `POST /api/projects/<id/import`) and choose
   `data/label_studio_prelabels.json` from step 2.

Import the **JSON**, not the JPEGs. The JSON carries one task per image *with*
the pre-labels already in it, so Label Studio creates 300 tasks that arrive with
the model's points drawn and you only move what is wrong. Uploading the folder
instead still works — the converter finds each frame again from the
`<clip_id>_<frame_idx>` tail of the name either way — but then you click all
15 joints on all 300 frames, which is the work this step exists to avoid.

Label Studio cannot open `file://` URIs in the browser. Serve the frames through its local-files feature:

```bash
# 1. rewrite the image URIs (the converter matches frames by file name, so nothing else changes)
python3 - <<'PY'
import json
t = json.load(open("data/label_studio_prelabels.json"))
pre = "file:///mnt/sharedOs/handstand-workspace/data/"
for task in t:
    task["data"]["image"] = "/data/local-files/?d=" + task["data"]["image"][len(pre):]
json.dump(t, open("data/label_studio_prelabels_ls.json", "w"))
PY
# 2. start Label Studio with local files enabled, rooted at data/
LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/mnt/sharedOs/handstand-workspace/data \
label-studio start --port 8080 --internal-host 0.0.0.0 --no-browser
```

3. In the project: **Settings → Cloud Storage → Add Source Storage → Local files**, path
   `/mnt/sharedOs/handstand-workspace/data/label_frames`, file filter `.*jpg`. Save it but do **not** sync it
   (syncing would create 300 duplicate tasks without pre-labels). Label Studio refuses to serve
   `/data/local-files/` URLs for a project without such a storage.
4. Import `data/label_studio_prelabels_ls.json` (not the `file://` version).

On the workstation this is already set up: Label Studio runs in the tmux session `tools` (window
`labelstudio`), the login is in `~/.config/handstand/label-studio.env`, and the project is
`handstand-keypoints` with the 300 tasks and pre-labels imported.

Check the pre-labels arrived by opening one task: it should show a skeleton
already drawn. A blank task is expected on 19 of the 300 frames — the
pre-labeller wrote no pre-label for those, because RTMPose found nobody or the
athlete reference refused every body it found. It does not tell you *which* of
the two happened (nothing in a Label Studio task could), so the review queue
carries the signal instead: those frames **lead** it, and each row lists all 15
joints in `low_score_joints`. Start there.

`data/label_studio_prelabels_fix78.json` is those same 19 frames re-run with the
orientation fallback (#78), written so it can be imported over them: **11 arrive
with a pre-label and 8 stay blank**. `data/labels/review_queue.csv` has already
been updated for it (its `match_rule` column), so the queue now leads with the 8
frames that are still empty.

## 5. Label

Work through `data/labels/review_queue.csv` **top to bottom**. The first rows are
the frames with **no pre-label at all** — all 15 joints for you to place, the most
work in the queue. After those come the frames whose pre-labels most likely need
correcting, worst first, which is where a correction is worth the most. Match
each row to its image by the `image` column, and use the other columns as the hint
they are:

* `low_score_joints` — the joints you must place. It lists all 15 on a frame with
  no pre-label; otherwise it names the ones RTMPose was unsure about, which got
  no point drawn for them.
* `max_disagreement` / `worst_joint` — two models put this joint in different
  places. Check it first, but read it as "the models disagree", not as "this
  point is wrong": on these frames it is often the other model that followed the
  trainer's leg.
* `stratum` — `trainer_contact` frames are the hard ones by construction.
* `rotated_used` — the pre-labels came from the model looking at the frame
  upside down, which is the normal case for a hold.
* `match_rule` — why that body is on the frame at all. `keypoint_gap` means the
  MediaPipe athlete's own joints agreed with it; `orientation_fallback` means
  the two models read the body the other way up and the inverted one that
  overlaps best was taken — worth a look first; `none` means there was **no
  reference** to match against, so nobody could tell the athlete from the
  trainer and the most confident body is what you got. Empty on the rows the
  #78 re-run never touched.

Then do what the pre-labels did not do: for each joint you can see, check the
point and move it if it is wrong. `left`/`right` is the **athlete's** own left
and right, not the left and right of the picture: in a handstand filmed from
the front, the athlete's left arm is on the right of the screen. Ignore the
trainer completely.

| what you see | what to do |
| --- | --- |
| the pre-label is right | leave it |
| the pre-label is on the wrong spot | drag it to the joint |
| the joint is visible but has no pre-label | place a point on it |
| the joint is hidden (behind the trainer, out of frame) | **place no point** |
| the whole frame is unusable | set `occluded_or_unsure` to `occluded` or `unsure` |

A missing point *is* the "not visible" answer: it produces no row in the CSV, and
a scorer counts it as a joint the model was never expected to find. Do not guess
where a hidden joint would be — a guessed point is worse than no point.

Label Studio (checked against 1.23.1) has no per-keypoint visibility attribute,
so the config does not pretend to have one; the `occluded_or_unsure` choice is
the per-image safety net. If a later version adds per-keypoint visibility, the
converter already reads the `occluded`/`visible` keys such a point would carry.

## 6. Export

**Export** → *Export to JSON*, with all annotations. Save it as
`data/label_studio_export.json` (any path works; the next step takes it as an
argument).

This is unchanged by the pre-labels. A task you accepted without touching is an
ordinary annotation once you submit it, so the export is the same file it would
have been without step 2, and the import below does not know or care that the
first point on a joint came from a model.

## 7. Convert to pixels

```bash
cd pipeline
uv run python -m handstand.labels import ../data/label_studio_export.json
```

Label Studio stores a keypoint as a percentage of the image, which is
resolution independent and therefore useless on its own. The converter reads
`data/label_frames/manifest.csv` for the display size of each frame and turns
percentages into display-frame pixels with the same rule the keypoint parquets
were written with (`x = percent / 100 * (width - 1)`):

```
data/labels/keypoints.csv
clip_id, frame_idx, joint, x, y, visible, labeler, labeled_at
6508f9b355bd,122,left_wrist,288.0,702.4,true,someone@example.com,2026-09-27T10:05:00Z
```

A pre-label written by `handstand.prelabel` uses the **same** conversion in the
other direction, so a point that survives the export lands back on the pixel the
model predicted. A round trip of the whole file — pre-label to export to
`keypoints.csv` — is covered by `tests/test_prelabel.py`, so the two converters
cannot drift apart.

* `visible` is `false` for a point the tool flagged occluded and for every point
  of an image marked `occluded`/`unsure`. The coordinates are kept either way:
  "here, but I am not sure" is information a scorer can use.
* `labeler` and `labeled_at` come from the annotation that placed the point.
* **The import is idempotent.** Rows are keyed by
  `(clip_id, frame_idx, joint)`, so importing the same export twice changes
  nothing, and importing a corrected export rewrites exactly the keys it
  mentions and leaves the rest of the CSV alone. Re-import freely.
* Frames that are not in the manifest (an image you labelled by hand, a frame
  from an older sample) are skipped and counted — there is no recorded size to
  convert them against, and guessing one would silently shift every point.
* With several labelers, the last annotation of an export wins for a given joint
  and the import says how many joints were labelled twice.

Useful flags: `--manifest`, `--out`, `--data`.

## Hold shapes: label every hold's shape

The dataset mixes handstand types, and the shape matters **per hold**, not per
clip: one clip can hold a line and then a tuck, so 26 clips in
`data/features/mediapipe/hold_summary.csv` mix shapes. A rough pass over the 308
holds found about 155 line, 82 straddle/split, 38 tuck, 16 pike and 17
unmeasured — which is why this is a small Label Studio project with one image
per **hold**, not per clip.

**Weekly ingest (#86):** `uv run python -m handstand.ingest` catalogues the new
clips, runs the pipeline over them and queues only their NEW holds for this
review — see [`ingest.md`](ingest.md); its `--label-studio` flag imports the
new tasks into this project directly, and its report says how many holds are
waiting.

| who | holds taken |
| --- | --- |
| #28 reference, #29/#30 scoring and tuning, #32–#34 line fault classifier | **line holds only** |
| #16 pose bake-off | every shape, reported per shape |
| `handstand.frame_sampler` (via the catalogue's `skill` column) | `line` by default |

The choices are `line`, `straddle`, `split_stag`, `tuck`, `pike`, `other`,
`not_a_hold`, `walk`, `mexican` (#86 — hotkeys 1–9, the exact order project 3
carries). The last three came from your review: **`not_a_hold`** is a
detector false hold (a 0.4 s "hold" whose middle frame shows an empty gym) —
not a shape, so it never becomes a clip's skill and it is reported separately
per clip as evidence for tuning `phases.MIN_HOLD_S`; **`walk`** is a
handstand walk or hand step — not line, but kept as training data for the
hand-step detector (#71); **`mexican`** is the deep backbend, a real shape like
any other, which only you label — `predict_shape` has no rule for any of the
three. `unmeasured` exists for the **pre-label only** and never becomes a
label: a hold whose leg separation, knee or hip median was never measured
still gets an image and a task, it just arrives with nothing preselected.

```
handstand.hold_shapes prelabel  ->  data/label_frames_holds/*.jpg + manifest.csv
                                    data/label_studio_hold_shapes.json
                                    tools/labeling/hold_shapes_config.xml
Label Studio (separate)         ->  data/label_studio_hold_shapes_export.json
handstand.hold_shapes import    ->  data/labels/hold_shapes.csv
handstand.hold_shapes summary   ->  counts + catalogue skill column
```

### 1. Pre-label

```bash
cd pipeline
uv run python -m handstand.hold_shapes prelabel
```

For every hold in `data/features/mediapipe/hold_summary.csv` the frame at the
hold's middle time — `(hold_start_ms + hold_end_ms) / 2`, nearest frame — is
decoded in display orientation with the sampler's own decoder and written as
`data/label_frames_holds/<clip_id>_h<hold_id>.jpg`, next to a
`manifest.csv` (`image, clip_id, hold_id, frame_idx, t_ms, hold_duration_s,
predicted_shape, reason`).

The shape itself is `predict_shape()`, in this order: knees under 120° is a
`tuck`; legs over 45° apart is a `straddle` (change it to `split_stag` when one
leg points forward — no number can decide that); hips under 140° is a `pike`;
otherwise a `line`. The thresholds are named module constants
(`TUCK_KNEE_DEG`, `STRADDLE_LEG_DEG`, `PIKE_HIP_MAX_DEG`) and are **for
pre-labelling only**: the guess arrives preselected in Label Studio and your
review is the truth. A hold with a missing median is predicted `unmeasured` and
gets no preselection at all.

A clip whose video is missing or unreadable is skipped with a note instead of
ending the run, and the run prints how many holds were written per predicted
shape:

```
pre-labelled 300 of 308 hold(s) in 48s -> .../label_frames_holds/manifest.csv
  written per predicted shape: line=154 straddle=75 split_stag=0 tuck=38 pike=16 other=0 not_a_hold=0 walk=0 mexican=0 unmeasured=17
  images: .../label_frames_holds (162 clip(s))
  tasks: .../label_studio_hold_shapes.json
  config: .../tools/labeling/hold_shapes_config.xml
  8 hold(s) skipped with 1 clip(s):
    244275cd7059: clip 244275cd7059 is WhatsApp Video ...mp4 in .../videos, but that file is missing
```

Each task's `image` is Label Studio's **local-files** URL —
`/data/local-files/?d=label_frames_holds/<clip_id>_h<hold_id>.jpg`, the path of
the JPEG relative to the data dir. That is the form a browser can load
(`file://` URIs are refused): Label Studio serves it when it runs with
`LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT` set to the data dir — the start
described in the keypoint project's *Create the project* above — and the
project has the local storage set up in *Create the project* below.
`--image-base URL` is the escape hatch for serving the frames from somewhere
else instead.

Useful flags: `--source`, `--clips CLIP_ID …` (only those clips' holds),
`--skip-existing` (skip holds that already have an image or a reviewed row —
a weekly run only adds NEW holds, `docs/ingest.md`), `--limit N`, `--videos`,
`--data`, `--image-base`, `--out-json`, `--config`.

### 2. Create the project

1. **Create Project**, name it e.g. `handstand-hold-shapes`.
2. Open **Settings → Labeling Interface** and paste the contents of
   [`tools/labeling/hold_shapes_config.xml`](../tools/labeling/hold_shapes_config.xml)
   (regenerated by every `prelabel` run — edit the module, not the file). The
   header line `clip / hold / duration / reason` is the task's single `info`
   field, read as `$info`: Label Studio 1.23 parses a `value` as ONE variable
   whose name runs to the end of the attribute, so a `value` of
   `$clip_id / hold $hold_id / ...` looks for a task key carrying that whole
   sentence and the import fails with `key is expected in task data`.
   `prelabel` joins the four parts into `info` instead of letting the config
   template them. Below the header come the image and one required single
   choice with the nine labels (`line` … `mexican`).
3. **Settings → Cloud Storage → Add Source Storage → Local files**, path
   `data/label_frames_holds`, file filter `.*jpg` — this is how project 3,
   `handstand-hold-shapes`, is set up. Save it but do **not** sync it
   (syncing creates duplicate tasks without the preselections). Label Studio
   refuses to serve `/data/local-files/` URLs without such a storage, and
   serves them only when `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT` is the data
   dir — the same two settings as step 4 above, with this directory instead.
4. **Import** `data/label_studio_hold_shapes.json` — the JSON, not the JPEGs:
   the tasks arrive with the predicted shape already selected, so a hold the
   model read correctly is one keystroke, and with their `image` already in
   the `/data/local-files/?d=label_frames_holds/…` form.

### 3. Label

One task per hold: look at the image, keep the preselected shape if it is
right, change it if it is not. Hotkeys **1–9** are `line`, `straddle`,
`split_stag`, `tuck`, `pike`, `other`, `not_a_hold`, `walk`, `mexican`, so a
clean pass is one key plus `Down` per hold. The header says which clip and hold
you are looking at, how long it was held and why the pre-label said what it
said — a `reason` of `not measured: ...` means the features could not see the
legs, so decide entirely from the image.

### 4. Export and import

**Export → Export to JSON** and save it anywhere (e.g.
`data/label_studio_hold_shapes_export.json`), then:

```bash
cd pipeline
uv run python -m handstand.hold_shapes import ../data/label_studio_hold_shapes_export.json
```

writes `data/labels/hold_shapes.csv` with `clip_id, hold_id, shape,
predicted_shape, agreed, labeled_at`. The **last** annotation of a task wins,
tasks without an annotation are skipped, `agreed` says whether the reviewed
shape matched the pre-label, and re-importing the same export changes nothing
(the rows are keyed by clip and hold).

### 5. Summary and the catalogue

```bash
uv run python -m handstand.hold_shapes summary
uv run python -m handstand.hold_shapes summary --write-catalogue
```

`summary` prints the holds per shape, the **per-clip skill** — the single shape
all of a clip's holds share, or `mixed` when they do not — and how often the
pre-label matched the review. `not_a_hold` never contributes to the skill (a
clip with line holds plus a false hold is `line`, not `mixed`; a clip whose
every hold is false gets no skill), and the false holds are listed **separately,
per clip** — they are the evidence for tuning `phases.MIN_HOLD_S`.
`--write-catalogue` fills that skill into the
`skill` column of `data/catalogue.csv` and nothing else: clips with no reviewed
holds keep whatever they had, and the file is written atomically. Mixed clips
are written as `mixed`, never as a guess at which shape they mostly are.

### Shape model

`predict_shape` above is a hand-written rule, and on the user's review it agreed
with only 270 of 504 holds (53.6 %). A learned classifier now replaces it in the
pre-label. It is trained on the reviewed **whole holds that are not mixed** plus
the reviewed **segments of `hold_segments.csv`** (a mixed hold's own label cannot
describe it, so only its segments teach the model); `not_a_hold` and any label
with fewer than five rows are dropped and listed in the report. Its features are
the median/IQR columns both feature tables share, plus the hold duration and the
detected view width.

```bash
cd pipeline
uv run python -m handstand.shape_model evaluate   # report only, no model
uv run python -m handstand.shape_model train      # evaluate, then fit and write
```

`evaluate` compares the rule baseline with logistic regression, a decision
tree, a random forest and gradient boosting using **grouped** cross-validation:
every split keeps a clip's holds and segments on one side, so the headline
accuracy is not inflated by the same clip appearing in train and test.
Hyper-parameters are chosen by an inner grouped CV on the training folds only.
The report — `data/reports/shape_model/<timestamp>.txt` — gives each family's
outer accuracy, balanced accuracy, macro-F1, per-class recall, confusion matrix,
accuracy by origin and view, and how many predictions clear p ≥ 0.6 / 0.8 (the
share a labelling session could confirm instead of deciding). `train` fits the
winner on all rows and writes `data/models/shape_model.json`; its printed
accuracy is the grouped CV estimate it is expected to reach.

When that JSON exists, `hold_shapes prelabel` predicts with it and the task's
preselection reads `model <kind> p=<probability>`; without it — or for a hold
missing the features — the old rule stands in unchanged. The JSON is
**version 1** and self-contained: feature names, imputation medians, and the
winner's arrays (coefficients, per-leaf class distributions, or regression trees
plus raw `init` scores and `learning_rate`). `shape_model.predict_json` evaluates
it with numpy only, and that function is the contract the iOS app port mirrors.

### 6. Using the labels downstream

```python
from handstand.hold_shapes import is_line_hold, line_holds, load_hold_shapes

shapes = load_hold_shapes()             # (clip_id, hold_id) -> reviewed shape
is_line_hold("6508f9b355bd", 0, shapes)  # False when the hold is unlabelled
line_holds(hold_summary_rows, shapes)    # the rows a line-only stage wants
```

`is_line_hold` is **False for an unlabelled hold**, so a hold nobody reviewed
can never sneak into line-only data: until the review is imported there are no
line holds at all. That is the one filter the #28 reference, the #29/#30
scoring and tuning and the #32–#34 fault classifier need; the #16 bake-off
takes every hold and reports per shape instead.

## Segments of mixed holds

The hold-shape review shows **one** frame per hold — the middle one — so its
label describes that snapshot, not the whole hold. That is wrong for a *mixed*
hold: a flow (split to line, tuck to line) is one hold whose shape changes
inside itself. `handstand.segments` finds those parts; this review labels each
part from **several** frames, so the line part of a mixed hold can be used
without the straddle or tuck around it.

Only segments of a hold that `data/features/mediapipe/hold_segments.csv` marks
`mixed` get a task. A segment's image is a horizontal **strip of three frames**
at 25 %, 50 % and 75 % of the segment, decoded in display orientation, scaled
to the same height (at most 480 px) with the time in seconds drawn in each
frame's corner. A segment shorter than 300 ms gets its middle frame only — three
frames of a tenth of a second would be the same picture.

```bash
cd pipeline
uv run python -m handstand.segment_shapes prelabel
uv run python -m handstand.segment_shapes import ../data/label_studio_segment_shapes_export.json
uv run python -m handstand.segment_shapes summary
uv run python -m handstand.segment_shapes push
```

`prelabel` writes `data/label_frames_segments/<clip_id>_h<hold_id>_s<segment_id>.jpg`,
`manifest.csv`, `data/label_studio_segment_shapes.json` and
`tools/labeling/segment_shapes_config.xml`. The choices and hotkeys are the
hold-shape project's own (`line` 1, `straddle` 2, `split_stag` 3, `tuck` 4,
`pike` 5, `other` 6, `not_a_hold` 7, `walk` 8, `mexican` 9): a clean pass is one
key plus `Down` per segment. The header says which clip, hold and segment this
is, its window and duration, and the existing hold label. The segment's
`shape_guess` arrives preselected when it is a real shape; an unmeasured
segment has no preselection. `--skip-existing` makes a rerun add only new
segment keys, exactly like the hold-shape queue.

`push` imports the task file into the project titled
`handstand-segment-shapes`, creating it with the generated config when it does
not exist and skipping segment keys the project already holds. After the
project is found or created it also makes sure the project has a local-files
storage for `data/label_frames_segments` (JPEGs only, blob URLs, no recursive
scan — the same settings as the hold-shape project), so the task images load
instead of answering 404. It reads the same
`~/.config/handstand/label-studio.env` credentials as the hold-shape push
and never prints the password. `summary` prints the queued/reviewed counts, the
labels per shape (count and seconds), how often the review agreed with the
guess, and the resulting line windows.

A **mixed hold labelled `line` counts for line uses only through its reviewed
segments**, never through the hold label itself — that label came from one
snapshot. An unmixed hold reviewed `line` still counts as a whole hold.
`handstand.segment_shapes.line_windows()` returns both kinds:
whole unmixed line holds (`origin="hold"`) and reviewed line segments of at
least 2 s (`origin="segment"`), so the next issue can use the reference and
scoring on the line parts only.

## Reference review (line holds)

The catalogue's annotations are mostly what the pipeline already measured, and
the reference build (#27/#28) needs line holds the user has judged. This project
asks only the two things a model cannot: is a hold good enough to be the
**reference**, and is it against a **wall**. One `fill`, one `prelabel`, one
Label Studio review, one `import`.

```
handstand.reference_review fill      ->  fills EMPTY catalogue cells (backup first)
handstand.reference_review prelabel  ->  data/label_frames_reference/<clip>_h<hold>_<q>.jpg
                                         data/label_studio_reference_review.json
                                         tools/labeling/reference_review_config.xml
Label Studio (separate)              ->  an export JSON
handstand.reference_review import    ->  data/labels/reference_review.csv
                                         + catalogue good_clip and wall notes
```

### 1. Fill the catalogue

```bash
cd pipeline
uv run python -m handstand.reference_review fill --dry-run
uv run python -m handstand.reference_review fill
```

`fill` writes only **empty** cells, so a value typed by hand is never touched:
`hold_s` from the longest hold of the clip in `hold_summary.csv` (rounded to
0.1), `outcome` (`hold` when the clip has a hold, else `no_hold`), and `skill`
from the reviewed hold shapes (via the same
`s = build_summary(...).clip_skills` logic as `handstand.hold_shapes
summary --write-catalogue`, so `mixed` and the `not_a_hold` exclusion match).
`camera_angle` is **not** touched: it is a person's answer — until view detection
(#74) exists — because the reference build keeps side-view holds only and the
review says nothing about the camera, so an empty cell stays empty for the user
to fill in.
The one non-empty edit is `notes`: the word `trainer` is **appended** when
`trainer_report.csv` says a second person is in the clip and the cell does not
already carry the word. `full_body` and `good_clip` are left alone here —
`good_clip` comes from the review import, `full_body` is not measured reliably
yet. Rows with `missing: true` are skipped. The catalogue is copied to
`data/backups/catalogue-<timestamp>.csv` before every write, and `--dry-run`
prints the same counts and writes nothing.

### 2. Pre-label the line holds

```bash
uv run python -m handstand.reference_review prelabel
uv run python -m handstand.reference_review prelabel --min-duration 0
```

This takes the **line** holds of `data/features/mediapipe/hold_summary.csv`
(skipping clips flagged `missing` in the catalogue and holds shorter than
`--min-duration`), longest first, and writes three frames per hold at
**25 %, 50 % and 75 %** of `[hold_start_ms, hold_end_ms]` (nearest frame, the
sampler's own decoder) as
`data/label_frames_reference/<clip_id>_h<hold_id>_<q>.jpg`. A hold below
`--min-duration` (default `3.0` s, `MIN_DURATION_S` in the module) can never be
the reference, so it gets no task and no frames; the summary prints how many
were left out (`N line hold(s) shorter than 3.0 s left out`). Pass
`--min-duration 0` to review every line hold. A frame file that already exists
is left alone; a clip whose video is missing is skipped with a note rather than
ending the run. One Label Studio task per hold goes to
`data/label_studio_reference_review.json`; its `info` header reads
`clip / hold / duration / line dev <line_deviation_median> / sway sd
<com_sway_sd>` (two decimals, `n/a` when a feature was never measured). There is
no prediction: the user decides from scratch.

### 3. Create the project

1. **Create Project**, name it `handstand-reference-review`.
2. Open **Settings → Labeling Interface** and paste the contents of
   [`tools/labeling/reference_review_config.xml`](../tools/labeling/reference_review_config.xml)
   (regenerated by every `prelabel` run — edit the module, not the file). It
   shows `$info`, the three frames side by side in a `display:flex` view, the
   required single `reference` choice (`yes` hotkey 1, `no` hotkey 2) and the
   optional `wall` choice (`wall` hotkey 3). Every `$` is a lone `$identifier`:
   Label Studio 1.23 reads a `value` as one variable name, so the header is
   joined into a single `info` field instead of being templated.
3. **Settings → Cloud Storage → Add Source Storage → Local files**, path
   `data/label_frames_reference`, file filter `.*jpg`. Save it but **do not
   sync it**, and set the bucket option **Treat every bucket object as a source
   file to OFF** — syncing or the wrong bucket mode creates duplicate tasks
   without their task data. Label Studio serves the `/data/local-files/` URLs
   only with the storage present and `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT`
   set to the data dir (as in the keypoint project's *Create the project*).
4. **Import** `data/label_studio_reference_review.json` — the JSON, not the
   JPEGs.

### 4. Label

One task per hold, read the three images together and judge:

* **Straight?** Wrists, shoulders, hips and ankles in one vertical line.
* **Open shoulders?** No closed/collapsed shoulder angle.
* **No banana or pike?** No arch through the back and no folded hips.
* **Legs together?** No straddle or split.
* **Steady for >= ~5 s?** Calm, not a wobbling balance.
* **No trainer touching?** The trainer is not holding or spotting the body.

Answer `yes` (hotkey 1) only when the hold is good enough to be the reference.
**When unsure, answer `no`** (hotkey 2). Check `wall` (hotkey 3) when the body
is against a wall — a wall hold is never reference-worthy.

### 5. Export and import

**Export → Export to JSON**, save it (e.g.
`data/label_studio_reference_review_export.json`), then:

```bash
cd pipeline
uv run python -m handstand.reference_review import ../data/label_studio_reference_review_export.json
```

This writes `data/labels/reference_review.csv` with `clip_id, hold_id,
reference, wall, labeled_at` (the last non-cancelled annotation wins; re-import
replaces rows by clip and hold, so it is idempotent), then updates the
catalogue, backup first: `good_clip` is **overwritten** — `1` for a clip with at
least one `yes` hold that is not a wall, `0` when its reviewed holds are all `no`
or wall — and a clip with any wall hold gets `wall` appended to `notes` once.
The reference build reads:

```python
from handstand.reference_review import load_reference_holds

load_reference_holds()   # {(clip_id, hold_id) of holds: yes and not wall}
```

## Fault windows (line-hold faults)

The line-window review above finds the stretches of video that are handstands
and long enough to judge. This stage turns a stratified sample of those windows
into Label Studio tasks, asks for every fault visible in each one, and imports
the answer as one row per window for the fault model (#32). One `prelabel`, one
Label Studio review, one `import`.

```
handstand.fault_windows prelabel  ->  data/label_frames_faults/<window_key>.jpg
                                       data/label_frames_faults/manifest.csv
                                       data/label_studio_fault_windows.json
                                       tools/labeling/fault_windows_config.xml
Label Studio (separate)           ->  an export JSON
handstand.fault_windows import    ->  data/labels/fault_windows.csv
handstand.fault_windows summary   ->  queue, label and candidate counts
```

### 1. Pre-label the sample

```bash
cd pipeline
uv run python -m handstand.fault_windows prelabel
```

By default it scores every line window of at least 2 s (`--min-duration`, also
the short-hold cutoff for the strip: a window below 300 ms gets one middle
frame instead of three) against `data/references/reference-line.json` using
`handstand.score`. It picks `--target` windows (default 200) split between the
score extremes (`--extreme-fraction`, default half: the lowest and highest
scoring windows) and a seeded random sample of the rest (`--seed`, default 0).
Both the extremes and the random part are drawn round-robin across
`(session_date, athlete)` groups so sessions and athletes stay represented. A
window already present in `data/labels/fault_windows.csv` is **reviewed**: it is
excluded from selection and dropped from any resumed queue, so it is never
relabelled. `--skip-existing` keeps already-rendered strips and merges new
tasks into an existing manifest and JSON instead of rewriting them; without it
the manifest and task file are replaced by this run.

Each selected window becomes one strip at
`data/label_frames_faults/<window_key>.jpg` (`<clip_id>_h<hold_id>_<start_ms>_<end_ms>`),
three frames side by side at **25 %, 50 % and 75 %** of the window (nearest
frame; only the middle frame when the window is under 300 ms), scaled to one
height with each frame's time in its corner. The strip path, score, selection
bucket (`low`, `high` or `random`) and catalogue session/athlete are recorded in
`data/label_frames_faults/manifest.csv` and each task's `info` line; there is no
prediction. A clip whose video or feature parquet is missing is reported and
skipped without ending the run. The task file is
`data/label_studio_fault_windows.json`.

### 2. Create the project and label

1. **Create Project**, name it `handstand-fault-windows`.
2. Open **Settings → Labeling Interface** and paste the contents of
   [`tools/labeling/fault_windows_config.xml`](../tools/labeling/fault_windows_config.xml)
   (regenerated by every `prelabel` run — edit the module, not the file). It
   shows the `info` line, the strip image, and a required `faults` choice with
   `choice="multiple"`: `banana` (1), `pike` (2), `bent arms` (3), `closed
   shoulders` (4), `overbalance` (5), `underbalance` (6), `knee bend` (7) and
   `none` (8). Every `$` is a lone `$identifier` (`$info` and `$image`).
3. **Settings → Cloud Storage → Add Source Storage → Local files**, path
   `data/label_frames_faults`, file filter `.*jpg`. Save it but **do not sync
   it**, and set the bucket option **Treat every bucket object as a source file
   to OFF**; Label Studio serves `/data/local-files/` only with the storage
   present and `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT` set to the data dir (as
   in the keypoint project's *Create the project*). Without a local-files storage
   re-run `prelabel` with `--image-base http://...` if the images are served
   elsewhere.
4. **Import** `data/label_studio_fault_windows.json` — the JSON, not the JPEGs.

For each window select **every** fault visible in the strip; pick `none` only
when no fault is present. A window may show several faults at once.

### 3. Export and import

**Export → Export to JSON**, save it (e.g.
`data/label_studio_fault_windows_export.json`), then:

```bash
cd pipeline
uv run python -m handstand.fault_windows import ../data/label_studio_fault_windows_export.json
uv run python -m handstand.fault_windows summary
```

`import` writes `data/labels/fault_windows.csv` with `clip_id, hold_id,
start_ms, end_ms`, one boolean column per fault (`banana`, `pike`, `bent_arms`,
`closed_shoulders`, `overbalance`, `underbalance`, `knee_bend`) and `none`,
plus `labeled_at`. Cells are lowercase `true`/`false`, and `none` is `true` only
when no fault was selected (selecting a fault and `none` together imports as
that fault with `none=false`). The last non-cancelled annotation with a choice
wins; choice names are normalized from display names
(`bent arms`, `closed shoulders`, `knee bend`) to their column names, unknown
labels are reported and skipped, and a task with no recognized choice is left
out. Rows already in `fault_windows.csv` that the export does not mention are
kept, and re-importing updates matching window rows in place, so the import is
atomic and idempotent.

`summary` prints queued tasks, reviewed rows per fault (multi-label, plus
`none`), and the number and duration of line windows of at least 2 s. Reviewed
windows are never selected or overwritten again: `prelabel` skips every key in
`fault_windows.csv`, and `import` only replaces rows named by the export.

### Second pass: rare-fault candidates

The first pass has too few positives for `pike`, `banana`, `bent_arms`,
`closed_shoulders` and `knee_bend`. `handstand.fault_candidates` ranks the
remaining windows for those five faults and writes another Label Studio import
for the same `handstand-fault-windows` project, without touching
`data/labels/fault_windows.csv`:

```bash
cd pipeline
uv run python -m handstand.fault_candidates prelabel
```

Its pool excludes every reviewed window and every window already queued in
`data/label_frames_faults/manifest.csv`:

* unselected line windows of at least 2 s;
* shorter line windows and holds of line-skill clips, down to `--min-duration`
  (1 s by default);
* holds reviewed as shape `pike` in `data/labels/hold_shapes.csv`, all flagged
  `shape-pike` because a pike shape and a pike fault are not the same question;
* geometric heuristics from the feature table: small `hip_angle` for pike,
  large `abs(banana)` for banana, small `elbow_angle` for bent arms, small
  `shoulder_angle` for closed shoulders and small `knee_angle` for knee bend.

It emits the top `--per-fault` candidates per fault (40 by default),
deduplicated across faults and labelled in `selection`/`info` (and the task's
`heuristics` field) with the fault:heuristic that picked them. Each selected
window gets a strip in `data/label_frames_faults/` and a task in
`data/label_studio_fault_candidates.json`; import that JSON into the existing
fault-window project. The manifest is
`data/label_frames_faults/candidates_manifest.csv`.

The report `data/reports/fault_candidates/<YYYY-MM-DD>.md` gives the candidate
counts per fault and checks each heuristic against the 196 reviewed windows
(threshold and top-k precision/recall), so the value of the pass is visible
before labelling begins.

## Troubleshooting

**`no frame can be sampled`** — the keypoints the sampler reads do not exist yet.
Run, in order:

```bash
uv run python -m handstand.pose_mediapipe --rotate auto --num-poses 3 \
    --running-mode image --min-detection 0.2 --min-presence 0.2
uv run python -m handstand.athlete --rotate auto
```

**The `clean_trainer` and `trainer_contact` strata come out empty** — the trainer
report is missing, so every clip counts as trainer-free. Generate it with
`uv run python -m handstand.trainer_report`.

**A frame is not the one you expected** — the sampler and the parquets agree by
construction (same `frame_idx`, same decoder), so check that you are looking at
`data/label_frames/` and not at a stale set from an earlier run; re-run the
sampler to rewrite both the images and the manifest together.

**Points look shifted by a pixel or two** — the display size in the manifest is
the size of the JPEG the labeler saw, and the conversion is exact in integer
pixels. If you resized an image by hand before importing it, re-import the
originals; the CSV's coordinates are in the frame's own pixels either way.

**Pre-labels do not show up in Label Studio** — the tasks were imported from
the folder of JPEGs rather than from `data/label_studio_prelabels.json`, or
Label Studio could not read the images. For the `file://` URIs it needs
`LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true` and
`LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT` pointing at `data/label_frames` (see
step 4); otherwise re-run with `--image-base http://...`. Importing the JSON
again creates a second set of tasks — delete the first.

**A pre-label is on the wrong joint** — RTMPose and MediaPipe disagree about
`left`/`right` in a handstand: it is easy for both to swap which arm is the
athlete's left when the athlete is upside down. The review queue's
`worst_joint` column is where this shows up first, and the `left`/`right` rule
in step 5 is the tiebreak.

**`max_disagreement` is 0.0000 for a whole column** — nothing was measured to
compare. Either `keypoints/mediapipe_athlete/auto/` is missing for those clips
(generate it as above) or the Vision athlete has no keypoints yet, so the frame
is scored on RTMPose's own confidence alone. A frame with one model measuring
every joint is not called disagreeing with nobody; it is simply unranked.
