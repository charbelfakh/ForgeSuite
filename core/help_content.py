"""Structured, Qt-free help content for ForgeStation.

Single source of truth for the in-app Help tab and the hover cards. Topics are
keyed by stable ids:

* ``overview`` / ``getting-started`` / ``forgeassist`` — narrative guides
* ``category:<Title>``  — a palette category (mirrors ``PALETTE_SECTIONS``)
* ``module:<NodeType>`` — one pipeline module (keys from ``NODE_SPECS``)
* ``model:<module_id>`` — one trainable/analysis model family (keys from ``MODULES``)

Module summaries and port lists are read from ``core.pipeline.specs`` so they can
never drift from the actual node definitions. ``tests/test_help_content.py``
asserts every module, category and model has an authored page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape

from core.examples import example_available, example_by_id
from core.models.modules import MODULES
from core.pipeline.specs import NODE_SPECS, get_node_spec, node_description


@dataclass(frozen=True)
class HelpTopic:
    """One renderable help page."""

    topic_id: str
    title: str
    kind: str  # "overview" | "guide" | "category" | "module" | "model"
    summary: str
    body_html: str
    related: tuple[str, ...] = ()
    example_id: str = ""  # loadable demo; rendered live (availability-aware) by the view


@dataclass(frozen=True)
class _ModuleHelp:
    """Authored fields for a module; combined with its spec into a HelpTopic."""

    purpose: str
    parameters: str = ""  # HTML (e.g. <ul>…</ul>); empty → "No parameters."
    when: str = ""
    tips: str = ""
    related: tuple[str, ...] = ()
    example: str = ""  # example_id (core.examples) for a one-click loadable demo


# ── Category taxonomy (ordered, mirrors ui PALETTE_SECTIONS) ──────────────────
# (title, member node types, one-line purpose, typical-flow HTML)
_CATEGORIES: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    (
        "General",
        ("SourceImageNode", "CropNode", "ConstantThresholdNode"),
        "Bring an image into the pipeline and do basic framing.",
        "Almost every pipeline starts with a <b>Source Image</b>, optionally followed by "
        "a <b>Crop</b> to focus on the part under inspection.",
    ),
    (
        "Preprocessing",
        ("BlurNode", "MorphologyNode", "ThresholdImageNode", "ContrastNode"),
        "Clean up and normalize the image before analysis.",
        "Typical order: <b>Contrast</b> (fix lighting) → <b>Blur</b> (remove noise) → "
        "<b>Threshold Image</b> (binarize) → <b>Morphology</b> (tidy the mask).",
    ),
    (
        "Color",
        ("ColorThresholdNode", "ColorPresenceNode"),
        "Segment or measure regions by HSV color.",
        "Use <b>Color Threshold</b> to isolate a colored region as a mask, or "
        "<b>Color Presence</b> to score how much of a color is present.",
    ),
    (
        "ROI",
        ("RoiRectangleNode", "RoiCircleNode", "RoiFreehandNode", "RoiCombineNode"),
        "Restrict analysis to a region of interest.",
        "Draw a rectangle / circle / freehand ROI, optionally <b>Combine</b> several, "
        "then feed the masked image into a tool or measurement.",
    ),
    (
        "Fixture",
        ("FixtureNode",),
        "Align the image to a reference frame using a located pose.",
        "A locator (e.g. <b>Template Match</b>) supplies a pose; <b>Fixture</b> warps the "
        "image so downstream ROIs and calipers land in the same place every time.",
    ),
    (
        "Anomaly Detection",
        ("ToolInferenceNode",),
        "Run a trained anomaly model to score and heatmap defects.",
        "Wire an image (or ROI crop) into <b>Anomaly Detection</b>; it outputs a defect "
        "<i>score</i> and a <i>heatmap</i>, usually followed by a <b>Threshold Verdict</b>.",
    ),
    (
        "Verdicts",
        ("ThresholdVerdictNode", "CountVerdictNode", "MathNode", "CombineNode"),
        "Turn measurements and scores into pass/defect decisions.",
        "Convert a score/count into a <i>verdict</i>, combine numbers with <b>Math</b>, or "
        "aggregate several verdicts with <b>Combine</b> for an overall result.",
    ),
    (
        "Outputs",
        ("DisplayOutputNode", "ScoreOutputNode", "HeatmapOutputNode",
         "BlobOverlayOutputNode", "CaliperMeasurementOutputNode", "PoseOutputNode"),
        "Tap and display results in the result panel.",
        "Attach an output node to whatever you want shown. <b>Display Output</b> accepts "
        "<i>any</i> wire and shows its result, no matter the type.",
    ),
    (
        "Edge Measurement",
        ("CaliperDistanceNode", "CaliperAngleNode", "CaliperPositionNode",
         "CalibrationConstantNode", "CalibrateMeasurementNode", "ToleranceVerdictNode"),
        "Measure edges, distances and angles, in pixels or real units.",
        "Calipers measure in pixels; add a <b>Calibration</b> (mm-per-pixel) and "
        "<b>Calibrate Measurement</b> to convert to mm, then judge with a "
        "<b>Tolerance Verdict</b>.",
    ),
    (
        "Geometry",
        ("CircleFitNode",),
        "Fit geometric primitives to the image.",
        "<b>Circle Fit</b> finds the dominant circle and reports its diameter as a "
        "measurement you can calibrate and judge.",
    ),
    (
        "Blob Analysis",
        ("BlobDetectNode", "BlobFilterNode"),
        "Detect and filter connected components (blobs).",
        "<b>Blob Detect</b> finds blobs by threshold; <b>Blob Filter</b> keeps only those "
        "matching area/shape rules. Count them with a <b>Count Verdict</b>.",
    ),
    (
        "Template Matching",
        ("TemplateMatchNode",),
        "Locate a prepared template in the image.",
        "<b>Template Match</b> finds the template and outputs matches plus a pose that can "
        "drive a <b>Fixture</b> or <b>Output Pose</b>.",
    ),
    (
        "Object Detection",
        ("ObjectDetectNode",),
        "Run a trained YOLO model to detect objects.",
        "<b>Object Detect</b> outputs a detection list (with oriented boxes) and a count; "
        "pair it with a <b>Count Verdict</b>.",
    ),
    (
        "Text / OCR",
        ("BarcodeReadNode", "QrCodeReadNode", "OcrReadNode",
         "TextMatchVerdictNode", "TextOutputNode"),
        "Read barcodes, QR codes and printed text.",
        "Read codes/text into a text list, then check it with a <b>Text Match Verdict</b> "
        "or show it with <b>Text Output</b> / <b>Display Output</b>.",
    ),
)

# Legacy / non-palette modules that still need a help page.
_EXTRA_MODULES: tuple[str, ...] = ("TextReadNode",)


# ── Per-module authored content ───────────────────────────────────────────────
_MODULE_HELP: dict[str, _ModuleHelp] = {
    "SourceImageNode": _ModuleHelp(
        purpose="This is where every pipeline starts — it's the camera feed for everything "
        "else. It loads the picture you want to inspect: either one image file, or a whole "
        "folder of pictures to check one after another.",
        parameters="<ul><li><b>Source</b>: pick a single image file, or a folder full of "
        "images to step through.</li><li><b>Start index</b>: if you chose a folder, which "
        "picture to begin on (0 = the first).</li></ul>",
        when="Add this first in almost every pipeline, then point it at your picture.",
        tips="Point it at a folder and press <b>Auto-run</b> (Shift+F5) to inspect a whole "
        "batch of parts automatically, one after another.",
        related=("CropNode", "category:General"),
    ),
    "CropNode": _ModuleHelp(
        purpose="Trims the picture down to just the rectangle you care about and throws "
        "away the rest — exactly like cropping a photo on your phone to focus on one corner.",
        parameters="<ul><li>The rectangle to keep — you draw it right on the image.</li></ul>",
        when="Use it to cut out background clutter so the later steps only look at the part "
        "that matters (it also makes things run faster).",
        tips="If the area you want isn't a simple fixed rectangle, use an <b>ROI</b> module "
        "instead — those can be circles or hand-drawn shapes.",
        related=("SourceImageNode", "RoiRectangleNode"),
        example="roi_crop",
    ),
    "ConstantThresholdNode": _ModuleHelp(
        purpose="A simple helper that just outputs one fixed number that you type in. Its job "
        "is to keep an important cut-off value in a single place so several checks can share it.",
        parameters="<ul><li><b>Threshold</b>: the number to output.</li></ul>",
        when="Handy when several pass/fail checks should all use the same limit — change it "
        "once here instead of in every check.",
        related=("ThresholdVerdictNode",),
    ),
    "BlurNode": _ModuleHelp(
        purpose="Gently softens the picture to wipe away the tiny grainy speckles a camera "
        "always adds (think of the 'static' on an old TV). This stops later steps from being "
        "fooled by that noise. It's like smoothing wrinkles out of a photo.",
        parameters="<ul><li><b>Method</b>: <b>Gaussian</b> = even, all-over smoothing (use "
        "this most of the time). <b>Median</b> = best at erasing scattered black/white dots.</li>"
        "<li><b>Kernel size</b>: the strength dial — bigger softens more, but also blurs away "
        "real detail. Start at 3.</li></ul>",
        when="Add it early, when the image looks grainy, before turning it black-and-white "
        "or counting things.",
        tips="Go easy near text, barcodes, or thin scratches — too much blur erases the very "
        "detail you're trying to read.",
        related=("ThresholdImageNode", "MorphologyNode", "ContrastNode",
                 "category:Preprocessing"),
        example="blur",
    ),
    "MorphologyNode": _ModuleHelp(
        purpose="Cleans up a black-and-white image by tidying its white shapes — removing "
        "tiny specks, filling small holes, or growing/shrinking the shapes. Like brushing "
        "crumbs off a surface or spackling little pinholes in a wall.",
        parameters="<ul><li><b>Operation</b>: <b>Open</b> = remove little specks; <b>Close</b> "
        "= fill small holes/gaps; <b>Erode</b> = shrink shapes; <b>Dilate</b> = grow shapes.</li>"
        "<li><b>Kernel size</b> and <b>iterations</b>: how strong the effect is.</li></ul>",
        when="Use it right after <b>Threshold Image</b> to scrub up the black-and-white "
        "picture before counting things.",
        tips="Specks around your object → Open. Holes inside your object → Close.",
        related=("ThresholdImageNode", "BlobDetectNode", "category:Preprocessing"),
        example="morphology",
    ),
    "ThresholdImageNode": _ModuleHelp(
        purpose="Turns the picture into pure black-and-white: anything brighter than a cut-off "
        "becomes white, anything darker becomes black (or the reverse). This makes shapes "
        "simple for the computer to count and measure.",
        parameters="<ul><li><b>Method</b>: <b>Binary</b> = you set a fixed cut-off; <b>Otsu</b> "
        "= it picks the cut-off automatically; <b>Adaptive</b> = the cut-off adjusts across the "
        "image, good for uneven lighting.</li><li>The <b>Threshold</b> / <b>block</b> / <b>C</b> "
        "values appear only for the method that needs them.</li></ul>",
        when="A very common step before counting blobs or measuring shapes.",
        tips="If the result looks speckly, add a <b>Blur</b> before it; tidy up after with "
        "<b>Morphology</b>.",
        related=("BlurNode", "MorphologyNode", "BlobDetectNode", "category:Preprocessing"),
        example="threshold_image",
    ),
    "ContrastNode": _ModuleHelp(
        purpose="Fixes brightness and contrast so parts look consistent even when the lighting "
        "changes — like auto-correcting a photo that came out too dark or washed-out.",
        parameters="<ul><li><b>Mode</b>: <b>Linear</b> = simple brightness/contrast dials; "
        "<b>Gamma</b> = brighten or darken the mid-tones; <b>CLAHE</b> = boosts detail in dark "
        "and bright areas. Only the chosen mode's settings are shown.</li></ul>",
        when="Use it early when the lighting varies between parts or drifts over time.",
        related=("BlurNode", "category:Preprocessing"),
        example="contrast",
    ),
    "ColorThresholdNode": _ModuleHelp(
        purpose="Keeps only the pixels of a specific color and blanks out everything else, "
        "leaving a black-and-white picture of just that colored area. Like using a highlighter "
        "that only marks one color.",
        parameters="<ul><li><b>Color range</b>: which colors to keep. Easiest is to click "
        "<b>Sample color from image…</b> and pick the color straight off a sample picture.</li></ul>",
        when="Isolate a colored feature — a colored wire, a label, a painted dab.",
        tips="Real-world color varies, so sample from a few examples and widen the range a "
        "little so it catches them all.",
        related=("ColorPresenceNode", "category:Color"),
        example="color_threshold",
    ),
    "ColorPresenceNode": _ModuleHelp(
        purpose="Measures how much of a chosen color is in the picture and gives back a single "
        "number (0 = none, 1 = the whole image). It answers 'is enough of this color there?'.",
        parameters="<ul><li><b>Color range</b>: which color to look for.</li></ul>",
        when="Yes/no checks — e.g. confirm a colored seal, sticker, or coating is present.",
        tips="Feed the number into a <b>Threshold Verdict</b> to turn it into a PASS/DEFECT.",
        related=("ColorThresholdNode", "ThresholdVerdictNode", "category:Color"),
        example="color_presence",
    ),
    "RoiRectangleNode": _ModuleHelp(
        purpose="Marks a rectangular 'area of interest' so the steps after it only look inside "
        "that box. Unlike Crop, it doesn't throw the rest of the image away — it just focuses "
        "attention. (ROI = Region Of Interest.)",
        parameters="<ul><li>The rectangle — you draw it on the image.</li></ul>",
        when="Point a tool at one specific spot on the part without cropping the whole picture.",
        related=("RoiCombineNode", "CropNode", "category:ROI"),
    ),
    "RoiCircleNode": _ModuleHelp(
        purpose="The same idea as ROI Rectangle, but the area of interest is a circle or oval "
        "instead of a box.",
        parameters="<ul><li>The circle — you draw it on the image.</li></ul>",
        when="Focus on round features like caps, holes, or lenses.",
        related=("RoiRectangleNode", "category:ROI"),
    ),
    "RoiFreehandNode": _ModuleHelp(
        purpose="An area of interest that you draw freehand, point by point, so it can follow "
        "any odd shape a box or circle can't.",
        parameters="<ul><li>The outline — click to drop each corner point.</li></ul>",
        when="Mask an irregular shape, like a curved part edge or a non-rectangular zone.",
        related=("RoiCombineNode", "category:ROI"),
    ),
    "RoiCombineNode": _ModuleHelp(
        purpose="Glues two areas of interest together into one — either adding them together, "
        "or keeping only the part where they overlap. Lets you build a complex inspection "
        "zone out of simple shapes.",
        parameters="<ul><li><b>Operation</b>: how the two areas combine (e.g. add them, or "
        "keep only the overlap).</li></ul>",
        when="When one rectangle or circle isn't enough to describe the area you care about.",
        related=("RoiRectangleNode", "RoiCircleNode", "RoiFreehandNode", "category:ROI"),
        example="roi_combine",
    ),
    "FixtureNode": _ModuleHelp(
        purpose="Makes your ROIs follow the part. Instead of moving the picture, it figures out "
        "where the part actually is and shifts/rotates any ROI wired to it to match — so a fixed "
        "box lands on the same feature even when the part is placed crooked or off-center.",
        parameters="<ul><li><b>pose</b>: where the part actually is — usually found by an "
        "<b>Object Detect</b> or <b>Template Match</b> module.</li></ul> Wire the <b>fixture</b> "
        "output into an <b>ROI</b> module's fixture input; the image itself is never changed.",
        when="When parts aren't held in a fixed jig and can shift or rotate between shots.",
        tips="The example below fixtures off a <b>Template Match</b> pose. For a model-driven "
        "version that follows a tilted part, see the <b>Fixture — OBB screw-aligned ROI</b> "
        "demo in the <b>Examples</b> menu (needs the trained YOLO-OBB model).",
        related=("TemplateMatchNode", "ObjectDetectNode", "RoiRectangleNode", "category:Fixture"),
        example="fixture",
    ),
    "ToolInferenceNode": _ModuleHelp(
        purpose="Runs a trained 'defect detector' on the picture. You teach it on good parts "
        "only, and then it flags anything that looks different. It gives back a defect <b>score</b> "
        "(higher = more suspicious) and a <b>heatmap</b> — a colored overlay showing <i>where</i> "
        "the odd-looking area is.",
        parameters="<ul><li><b>Model</b>: which trained detector to use.</li>"
        "<li><b>Threshold</b>: how suspicious is 'too suspicious' (usually suggested during "
        "training).</li></ul>",
        when="Great for surface defects — scratches, dents, stains — that are too varied to "
        "describe with simple rules.",
        tips="First train a model in the <b>Models</b> tab. Then send its score into a "
        "<b>Threshold Verdict</b> for a PASS/DEFECT.",
        related=("model:anomaly_detection", "ThresholdVerdictNode", "HeatmapOutputNode",
                 "category:Anomaly Detection"),
        example="anomaly_defect",
    ),
    "ThresholdVerdictNode": _ModuleHelp(
        purpose="Turns a number into a PASS or DEFECT decision by comparing it to a limit you "
        "set. If the score is over (or under) the line, it fails. This is the usual 'judge' at "
        "the end of a check.",
        parameters="<ul><li><b>Threshold</b>: the pass/fail line (or wire one in from a "
        "Constant module).</li></ul>",
        when="The standard way to turn an anomaly score or color amount into a yes/no result.",
        related=("ToolInferenceNode", "ConstantThresholdNode", "category:Verdicts"),
    ),
    "ToleranceVerdictNode": _ModuleHelp(
        purpose="Checks that a measurement is close enough to a target. It passes when the value "
        "is within 'target ± allowed wiggle room', and fails otherwise.",
        parameters="<ul><li><b>Nominal</b>: the target value.</li><li><b>Tolerance</b>: how far "
        "off is still OK (the ± amount).</li></ul>",
        when="For size checks — after measuring a distance, diameter, or angle.",
        related=("CalibrateMeasurementNode", "CaliperDistanceNode", "category:Edge Measurement"),
    ),
    "CountVerdictNode": _ModuleHelp(
        purpose="Checks that you found the right number of things and gives a PASS or DEFECT — "
        "for example 'exactly 4 holes', 'at least 1 defect', or 'between 2 and 5 parts'.",
        parameters="<ul><li><b>Mode</b>: <b>At least</b>, <b>Exactly</b>, or <b>In range</b>.</li>"
        "<li><b>Expected</b> (and <b>Max</b> for a range): the target count.</li></ul>",
        when="After anything that counts — Blob Detect/Filter, Object Detect, or Template Match.",
        related=("BlobFilterNode", "ObjectDetectNode", "category:Verdicts"),
    ),
    "MathNode": _ModuleHelp(
        purpose="A small calculator: it takes two numbers and adds, subtracts, multiplies, "
        "divides, or picks the bigger/smaller of them, giving back one combined number.",
        parameters="<ul><li><b>Operation</b>: which calculation to do on inputs a and b.</li></ul>",
        when="When you need to combine two measurements into one value before judging it.",
        related=("ThresholdVerdictNode", "category:Verdicts"),
        example="math",
    ),
    "CombineNode": _ModuleHelp(
        purpose="Merges several separate PASS/DEFECT checks into one final answer. The part "
        "passes only if <i>every</i> check passes — like a checklist where one failure fails "
        "the whole thing.",
        parameters="<ul><li>Nothing to set — just wire in two or more verdicts.</li></ul>",
        when="When a part has several independent checks and you want a single overall result.",
        related=("ThresholdVerdictNode", "category:Verdicts"),
    ),
    "CalibrationConstantNode": _ModuleHelp(
        purpose="Tells the pipeline how big a pixel is in the real world (millimetres per pixel), "
        "so measurements can be reported in real units instead of pixels.",
        parameters="<ul><li><b>mm per px</b>: how many millimetres one pixel covers.</li></ul>",
        when="Set this once you know your camera's scale (e.g. by measuring a known object).",
        related=("CalibrateMeasurementNode", "category:Edge Measurement"),
    ),
    "CalibrateMeasurementNode": _ModuleHelp(
        purpose="Converts a measurement from pixels into real units (millimetres) using the "
        "scale from a Calibration module. So '80 pixels' becomes, say, '12.5 mm'.",
        parameters="<ul><li>Wire in a <b>measurement</b> and a <b>calibration</b>.</li></ul>",
        when="Place it between a caliper/circle-fit and a Tolerance Verdict when you want real "
        "millimetre checks.",
        related=("CalibrationConstantNode", "ToleranceVerdictNode", "category:Edge Measurement"),
    ),
    "ScoreOutputNode": _ModuleHelp(
        purpose="Shows a number (a score) in the result panel so you can see it after a run.",
        when="When you just want to read a score. The all-purpose <b>Display Output</b> works too.",
        related=("DisplayOutputNode", "category:Outputs"),
    ),
    "HeatmapOutputNode": _ModuleHelp(
        purpose="Shows the colored 'defect map' from an anomaly check in the result panel, so "
        "you can see exactly where the suspicious area is.",
        when="To eyeball where a defect detector thinks something is wrong.",
        related=("ToolInferenceNode", "DisplayOutputNode", "category:Outputs"),
    ),
    "BlobOverlayOutputNode": _ModuleHelp(
        purpose="Shows the detected blobs drawn on top of the image, so you can see what was "
        "found and where.",
        when="To check what Blob Detect/Filter actually picked up.",
        related=("BlobDetectNode", "DisplayOutputNode", "category:Outputs"),
    ),
    "CaliperMeasurementOutputNode": _ModuleHelp(
        purpose="Shows a measurement (distance, angle, etc.) with its markings drawn on the "
        "image in the result panel.",
        when="To see exactly what was measured and where.",
        related=("CaliperDistanceNode", "DisplayOutputNode", "category:Outputs"),
    ),
    "PoseOutputNode": _ModuleHelp(
        purpose="Shows where a located part is and which way it's facing (its position and "
        "rotation) in the result panel.",
        when="To visualize how a found feature is positioned and oriented.",
        related=("TemplateMatchNode", "DisplayOutputNode", "category:Outputs"),
    ),
    "DisplayOutputNode": _ModuleHelp(
        purpose="The all-purpose 'show me the result' module. Wire <i>anything</i> into it — a "
        "score, an image, text, a pass/fail — and it displays that result in the panel. The "
        "easiest way to see what a module produced.",
        parameters="<ul><li>Nothing to set — just connect any module's output into it.</li></ul>",
        when="Drop it on the end of any module whenever you want to see what comes out.",
        tips="If text comes in (like a barcode), it's shown as a readable list, not scribbled "
        "over the image.",
        related=("ScoreOutputNode", "HeatmapOutputNode", "category:Outputs"),
    ),
    "BlobDetectNode": _ModuleHelp(
        purpose="Finds separate blobs — connected clumps of pixels — and counts them. A 'blob' "
        "is just any solid spot: a hole, a dot, a part, a stain. It hands back how many it found "
        "and where they are.",
        parameters="<ul><li><b>Threshold</b> settings: how bright/dark a pixel must be to count "
        "as part of a blob.</li><li><b>Min/max area</b>: ignore blobs that are too tiny or too "
        "huge.</li></ul>",
        when="Whenever you need to count or locate distinct spots: holes, droplets, parts.",
        tips="Clean the image first (Threshold + Morphology) so you count real blobs, not noise.",
        related=("BlobFilterNode", "model:blob_analysis", "CountVerdictNode",
                 "category:Blob Analysis"),
        example="blob_count",
    ),
    "BlobFilterNode": _ModuleHelp(
        purpose="Sifts a list of blobs and throws away the ones you don't want — keeping only "
        "those of the right size and roundness. Like a sieve that lets only certain blobs through.",
        parameters="<ul><li><b>Min/max area</b>: allowed size range.</li><li><b>Min/max "
        "circularity</b>: how round a blob must be (1.0 = a perfect circle).</li></ul>",
        when="Right after Blob Detect, to keep only the blobs that actually matter.",
        related=("BlobDetectNode", "CountVerdictNode", "category:Blob Analysis"),
        example="blob_filter",
    ),
    "CaliperDistanceNode": _ModuleHelp(
        purpose="Measures the distance between two edges — like holding a digital ruler across "
        "a gap. You draw a line across the feature and it finds the two edges and measures "
        "between them.",
        parameters="<ul><li><b>Scan line</b>: the line you draw across what you want to measure.</li>"
        "<li><b>Edge settings</b>: which edges to use and how strong they must be.</li></ul>",
        when="Measuring a gap, width, or thickness between two edges.",
        tips="Add <b>Calibration</b> + <b>Calibrate Measurement</b> to get the answer in "
        "millimetres instead of pixels.",
        related=("CalibrateMeasurementNode", "ToleranceVerdictNode", "category:Edge Measurement"),
        example="caliper_distance",
    ),
    "CaliperAngleNode": _ModuleHelp(
        purpose="Measures the angle between two edges — like a digital protractor. Useful for "
        "checking if something is square, bent, or tilted the right amount.",
        parameters="<ul><li>Two <b>scan regions</b> (one per edge) and how the angle is measured.</li></ul>",
        when="Checking squareness, a bend angle, or whether two edges line up.",
        related=("CaliperDistanceNode", "ToleranceVerdictNode", "category:Edge Measurement"),
        example="caliper_angle",
    ),
    "CaliperPositionNode": _ModuleHelp(
        purpose="Finds exactly where a single edge sits along a line you draw — handy for "
        "checking that an edge is present and in the right place.",
        parameters="<ul><li><b>Scan line</b>: the line you draw across the edge.</li>"
        "<li><b>Edge settings</b>: which edge to find and how strong it must be.</li></ul>",
        when="Presence checks ('is this edge here?') or position checks ('is it in the right spot?').",
        related=("CaliperDistanceNode", "category:Edge Measurement"),
        example="caliper_position",
    ),
    "TemplateMatchNode": _ModuleHelp(
        purpose="Finds a picture-within-a-picture. You give it a small reference snapshot (the "
        "'template') of what to look for, and it locates that pattern in the image — telling you "
        "where it is and how it's rotated.",
        parameters="<ul><li><b>Template</b>: the reference snapshot you capture of the feature "
        "to find.</li><li>Matching strictness settings.</li></ul>",
        when="Locating a known logo, marking, or part feature — and feeding its position into "
        "a <b>Fixture</b> to straighten the image.",
        related=("model:template_matching", "FixtureNode", "PoseOutputNode",
                 "category:Template Matching"),
        example="template_match",
    ),
    "ObjectDetectNode": _ModuleHelp(
        purpose="Uses a trained AI model (YOLO) to find and box specific objects in the image — "
        "and count them. Depending on the model it can draw simple boxes, tilted boxes, or even "
        "trace the exact outline (a mask) of each object.",
        parameters="<ul><li><b>Model</b>: which trained detector to use.</li><li><b>Confidence</b>: "
        "how sure it must be before reporting something.</li><li><b>Max detections</b>: a cap on "
        "how many to report.</li></ul>",
        when="Finding and counting specific objects — parts, components, features.",
        tips="Train the model in the <b>Models</b> tab first (Detect / OBB / Segment).",
        related=("model:object_detection", "ImageClassifyNode", "CountVerdictNode",
                 "category:Object Detection"),
        example="object_detect",
    ),
    "ImageClassifyNode": _ModuleHelp(
        purpose="Uses a trained AI model to label the <i>whole picture</i> with one category — "
        "for example 'good' vs 'defective', or which product it is. It tells you the label and "
        "how confident it is.",
        parameters="<ul><li><b>Model</b>: a trained classifier to use.</li></ul>",
        when="Simple good/bad or category sorting where you don't need to know <i>where</i> the "
        "feature is — just what the whole image is.",
        tips="Train it in the <b>Models</b> tab with Task “Classify”. Send the confidence number "
        "into a <b>Threshold Verdict</b> for a PASS/DEFECT.",
        related=("model:object_detection", "ObjectDetectNode", "ThresholdVerdictNode",
                 "category:Object Detection"),
        example="image_classify",
    ),
    "BarcodeReadNode": _ModuleHelp(
        purpose="Reads ordinary striped barcodes (the kind on product packaging) and gives back "
        "the text they contain.",
        parameters="<ul><li>Nothing to set — it reads any standard barcodes it sees.</li></ul>",
        when="Reading barcodes on labels and parts.",
        tips="Needs the barcode reader backend installed; without it, it simply finds nothing.",
        related=("QrCodeReadNode", "TextMatchVerdictNode", "category:Text / OCR"),
        example="barcode_read",
    ),
    "QrCodeReadNode": _ModuleHelp(
        purpose="Reads QR codes (the square pixel codes) and gives back the text inside them.",
        parameters="<ul><li>Nothing to set.</li></ul>",
        when="Reading QR codes specifically (it ignores striped barcodes).",
        related=("BarcodeReadNode", "TextMatchVerdictNode", "category:Text / OCR"),
        example="qr_read",
    ),
    "OcrReadNode": _ModuleHelp(
        purpose="Reads printed text from the image — like a computer 'reading' a label out loud. "
        "(OCR = Optical Character Recognition.)",
        parameters="<ul><li>Nothing to set.</li></ul>",
        when="Reading serial numbers, lot codes, or printed labels.",
        tips="Needs the Tesseract text-reader installed; without it, it finds nothing.",
        related=("TextMatchVerdictNode", "TextOutputNode", "category:Text / OCR"),
        example="ocr_read",
    ),
    "TextMatchVerdictNode": _ModuleHelp(
        purpose="Checks the text that was read against a pattern you set and gives a PASS or "
        "DEFECT — for example 'must start with ABC-' or 'must not contain the word FAIL'.",
        parameters="<ul><li><b>Pattern</b>: the text rule to check (a search pattern).</li>"
        "<li><b>Match mode</b>: pass if <b>any</b> match, if <b>all</b> match, or if <b>none</b> "
        "match.</li></ul>",
        when="Confirming a code is the right format, or that forbidden text isn't present.",
        related=("BarcodeReadNode", "OcrReadNode", "category:Text / OCR"),
    ),
    "TextOutputNode": _ModuleHelp(
        purpose="Shows the text/codes that were read in the result panel.",
        when="To see what was read. The all-purpose <b>Display Output</b> works too.",
        related=("DisplayOutputNode", "category:Text / OCR"),
    ),
    "CircleFitNode": _ModuleHelp(
        purpose="Finds the most obvious circle in the image and measures its size (diameter). "
        "Handy for round features like holes and caps.",
        parameters="<ul><li>Circle-finding settings (how big a circle to look for, how strict "
        "to be).</li></ul>",
        when="Measuring round features — holes, caps, bores.",
        tips="Add <b>Calibrate Measurement</b> to get a real diameter in mm, then judge it with "
        "a <b>Tolerance Verdict</b>.",
        related=("CalibrateMeasurementNode", "ToleranceVerdictNode", "category:Geometry"),
        example="circle_fit",
    ),
    # Legacy combined text node (kept for loading older pipelines).
    "TextReadNode": _ModuleHelp(
        purpose="Legacy combined text reader (barcode + OCR with a mode switch). Replaced "
        "by the dedicated Barcode / QR Code / Printed Text modules; kept so older saved "
        "pipelines still load.",
        when="Prefer the dedicated read modules in new pipelines.",
        related=("BarcodeReadNode", "QrCodeReadNode", "OcrReadNode", "category:Text / OCR"),
    ),
}


# ── Per-model authored content ────────────────────────────────────────────────
@dataclass(frozen=True)
class _ModelHelp:
    body: str
    related: tuple[str, ...] = field(default=())


_MODEL_HELP: dict[str, _ModelHelp] = {
    "anomaly_detection": _ModelHelp(
        body="<p>Learns what a <b>good</b> part looks like from defect-free images, then "
        "flags anything that deviates. Methods: <b>Patchwork</b> (PatchCore) and "
        "<b>Autoencoder</b>.</p><p><b>Trainable:</b> yes — train in the Models tab on a "
        "folder of good samples. Training also suggests a defect threshold.</p>"
        "<p><b>Used by:</b> the <b>Anomaly Detection</b> module (Tool Inference), which "
        "outputs a score + heatmap.</p>",
        related=("module:ToolInferenceNode", "category:Anomaly Detection"),
    ),
    "object_detection": _ModelHelp(
        body="<p>A trained <b>YOLO</b> model that detects and locates object classes, "
        "including oriented bounding boxes.</p><p><b>Trainable:</b> yes — train on a "
        "labelled dataset in the Models tab.</p><p><b>Used by:</b> the <b>Object Detect</b> "
        "module, which outputs detections + a count.</p>",
        related=("module:ObjectDetectNode", "category:Object Detection"),
    ),
    "template_matching": _ModelHelp(
        body="<p>A classical feature-matching method (ORB + RANSAC) that locates a prepared "
        "template pattern. <b>Not trained</b> — you capture a template image instead.</p>"
        "<p><b>Used by:</b> the <b>Template Match</b> module, which outputs matches and a "
        "pose for fixturing.</p>",
        related=("module:TemplateMatchNode", "category:Template Matching"),
    ),
    "blob_analysis": _ModelHelp(
        body="<p>Classical connected-component analysis. <b>Not trained</b> — it is driven "
        "purely by threshold/area/shape parameters.</p><p><b>Used by:</b> the <b>Blob "
        "Detect</b> / <b>Blob Filter</b> modules.</p>",
        related=("module:BlobDetectNode", "category:Blob Analysis"),
    ),
}


# ── Narrative guides ──────────────────────────────────────────────────────────
_OVERVIEW_BODY = """
<h2>Welcome to ForgeStation</h2>
<p>ForgeStation builds <b>visual inspection pipelines</b>: you wire together small
modules into a flow that takes an image and decides whether a part is good.</p>
<h3>How a pipeline works</h3>
<p>A pipeline is a graph of <b>modules</b> (nodes) connected by <b>wires</b>. Each
module has typed <b>ports</b>; a wire only connects ports of the same type (an
<i>any</i> port, used by <b>Display Output</b>, accepts everything). Data flows
left to right:</p>
<ol>
<li><b>Source</b> — load the image (<a href="forgehelp:module:SourceImageNode">Source Image</a>).</li>
<li><b>Prepare</b> — crop, fix lighting, reduce noise, threshold
(<a href="forgehelp:category:Preprocessing">Preprocessing</a>).</li>
<li><b>Analyze</b> — anomaly detection, blobs, calipers, template/object detection,
text/OCR.</li>
<li><b>Decide</b> — turn scores/counts/measurements into pass/defect
(<a href="forgehelp:category:Verdicts">Verdicts</a>).</li>
<li><b>Show</b> — tap results into the panel (<a href="forgehelp:category:Outputs">Outputs</a>).</li>
</ol>
<h3>Running</h3>
<p>Press <b>Run once (F5)</b> to run the whole pipeline, <b>Auto-run (Shift+F5)</b> to
sweep a folder of images, or right-click a node and choose <b>Run to here</b> to run up
to that point. Each module shows its run time and status colour.</p>
<h3>Models</h3>
<p>Some modules use trained <b>models</b> (anomaly detection, object detection). Train
and manage them in the <a href="forgehelp:model:anomaly_detection">Models</a> tab, then
select them in the module's properties.</p>
<h3>Getting help anywhere</h3>
<p>Hover any category, module, or model to see a quick description with a
<b>View full help →</b> link. Right-click a node, or open its properties, for the same.</p>
<p>Prefer to just describe what you want? <a href="forgehelp:forgeassist">ForgeAssist</a>,
the opt-in in-app assistant, can build and run pipelines for you from plain language.</p>
<p>New here? Start with <a href="forgehelp:getting-started">Build your first pipeline</a>.</p>
"""

_GETTING_STARTED_BODY = """
<h2>Build your first pipeline</h2>
<p>A minimal good/defect check in five steps:</p>
<ol>
<li><b>Add a Source Image.</b> Drag <a href="forgehelp:module:SourceImageNode">Source
Image</a> from the palette onto the canvas and point it at an image (or folder).</li>
<li><b>Focus the view.</b> Optionally add a <a href="forgehelp:module:CropNode">Crop</a>
and wire Source → Crop.</li>
<li><b>Analyze.</b> For surface defects, add <a href="forgehelp:module:ToolInferenceNode">
Anomaly Detection</a> and pick a trained model; for counting features, use
<a href="forgehelp:category:Blob Analysis">Blob Analysis</a>.</li>
<li><b>Decide.</b> Wire the score into a
<a href="forgehelp:module:ThresholdVerdictNode">Threshold Verdict</a> (or a count into a
<a href="forgehelp:module:CountVerdictNode">Count Verdict</a>).</li>
<li><b>See it.</b> Attach a <a href="forgehelp:module:DisplayOutputNode">Display Output</a>
to anything you want shown, then press <b>F5</b>.</li>
</ol>
<h3>Tips</h3>
<ul>
<li>Drag from a port to another port to wire modules; matching colours mean matching types.</li>
<li><b>Ctrl+Z / Ctrl+Y</b> undo/redo; <b>Ctrl+S / Ctrl+L</b> save/load pipelines.</li>
<li>Double-click a module to configure it; its dialog has a <b>View full help</b> link.</li>
<li>Prefer to describe the check in plain words? Let
<a href="forgehelp:forgeassist">ForgeAssist</a> build it for you.</li>
</ul>
<p>Next: browse the <a href="forgehelp:overview">overview</a> or any category in the tree.</p>
"""

_FORGEASSIST_BODY = """
<h2>ForgeAssist — the in-app assistant</h2>
<p><b>ForgeAssist</b> is an AI helper that lives in a side panel of the <b>Pipeline</b> tab.
Describe the inspection you want in plain language ("count the holes and fail if there
aren't exactly four") and it can read, build, validate, run, and <b>edit the live canvas</b>
for you — the same canvas you edit by hand.</p>

<h3>Offline by default</h3>
<p>ForgeStation runs offline, and ForgeAssist keeps it that way until <i>you</i> turn it on.
With no credential the panel reads "Assistant disabled (offline)" and makes <b>zero network
calls</b>. It only reaches out once you sign in — it is opt-in and network-gated.</p>

<h3>Turning it on</h3>
<p>Click the panel's credential button and pick one:</p>
<ul>
<li><b>Log in with Claude</b> — an OAuth login with your Claude subscription (Anthropic only).</li>
<li><b>Use an API key</b> — paste a key for Claude, ChatGPT, or Gemini. ForgeAssist is
provider-agnostic; the chooser lets you pick which one to use.</li>
</ul>
<p>Your credential is stored locally on this machine. Sign out at any time from the same button.</p>

<h3>What it can do</h3>
<p>ForgeAssist is deliberately limited to <b>six pipeline-scoped actions</b>: list the
available modules, read the current pipeline, replace it, validate it, run it, and list
presets. It has <b>no</b> access to your files, the shell, or the wider network — so it can
only ever touch the pipeline in front of you.</p>
<p>Every edit it makes lands as a <b>single step you can undo with Ctrl+Z</b>, and a broken
pipeline is rejected before it ever reaches the canvas.</p>

<h3>Permission modes</h3>
<p>A mode picker in the panel controls how much freedom it has. It defaults to the cautious
option — pick the one that matches how closely you want to supervise it:</p>
<ul>
<li><b>Ask questions</b> (default) — confirms with you before every edit and every run.</li>
<li><b>Accept edits</b> — applies edits automatically, but still asks before running.</li>
<li><b>Plan mode</b> — read-only: it can look and advise but never change or run anything.</li>
<li><b>Auto</b> — still confirms each edit and run, for chaining steps while you stay in the loop.</li>
<li><b>Bypass permissions</b> — applies edits and runs without asking (use with care).</li>
</ul>
<p>To keep costs in check, a session token budget pauses and asks before it spends beyond a
ceiling, so a long back-and-forth can't quietly run up a bill.</p>

<h3>Tips</h3>
<ul>
<li>Start in <b>Ask</b> or <b>Plan</b> mode until you trust a workflow, then loosen it.</li>
<li>If an edit isn't what you wanted, <b>Ctrl+Z</b> reverts it in one step.</li>
<li>Point it at a goal, not a recipe — "fail parts with a scratch" beats listing modules.</li>
</ul>
<p>New to pipelines? Read the <a href="forgehelp:overview">overview</a> first, then let
ForgeAssist help you <a href="forgehelp:getting-started">build your first one</a>.</p>
"""


# ── Registry assembly ─────────────────────────────────────────────────────────
def _module_to_category() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for title, node_types, _purpose, _flow in _CATEGORIES:
        for node_type in node_types:
            mapping[node_type] = title
    return mapping


_MODULE_CATEGORY = _module_to_category()


def _ports_html(ports: dict[str, str]) -> str:
    if not ports:
        return "<i>none</i>"
    return ", ".join(
        f"<code>{escape(name)}</code> ({escape(kind)})" for name, kind in ports.items()
    )


def _module_body(node_type: str, help_: _ModuleHelp) -> str:
    spec = get_node_spec(node_type)
    category = _MODULE_CATEGORY.get(node_type)
    parts = [f"<h2>{escape(spec['title'])}</h2>", f"<p>{help_.purpose}</p>"]
    parts.append(f"<p><b>Inputs:</b> {_ports_html(spec.get('inputs', {}))}<br>"
                 f"<b>Outputs:</b> {_ports_html(spec.get('outputs', {}))}</p>")
    parts.append("<h3>Parameters</h3>")
    parts.append(help_.parameters or "<p>No parameters.</p>")
    if help_.when:
        parts.append(f"<h3>When to use</h3><p>{help_.when}</p>")
    if help_.tips:
        parts.append(f"<h3>Tips</h3><p>{help_.tips}</p>")
    if category is not None:
        parts.append(
            f'<p><b>Category:</b> '
            f'<a href="forgehelp:category:{escape(category)}">{escape(category)}</a></p>'
        )
    return "\n".join(parts)


def render_example_section(example_id: str) -> str:
    """HTML for a module's Example section, evaluated *now* (availability-aware).

    Rendered live by the Help view (not baked into ``body_html``) so a model trained
    mid-session enables its link without an app restart. Returns "" if unknown.
    """
    example = example_by_id(example_id)
    if example is None:
        return ""
    parts = ["<h3>Example</h3>", f"<p>{escape(example.description)}</p>"]
    if example_available(example):
        parts.append(
            f'<p>▶ <a href="forgeexample:{escape(example.example_id)}">'
            f"Open this example in the pipeline →</a></p>"
        )
    else:
        parts.append(
            "<p><i>This example needs a model or asset that isn't on this machine, "
            "so it can't be opened here.</i></p>"
        )
    return "\n".join(parts)


def _build_registry() -> dict[str, HelpTopic]:
    topics: dict[str, HelpTopic] = {}

    topics["overview"] = HelpTopic(
        "overview", "Overview", "overview",
        "What ForgeStation is and how pipelines work.",
        _OVERVIEW_BODY, related=("getting-started",),
    )
    topics["getting-started"] = HelpTopic(
        "getting-started", "Build your first pipeline", "guide",
        "A five-step walkthrough for new users.",
        _GETTING_STARTED_BODY, related=("overview", "forgeassist"),
    )
    topics["forgeassist"] = HelpTopic(
        "forgeassist", "ForgeAssist (assistant)", "guide",
        "The opt-in, offline-by-default in-app AI assistant that can build and run pipelines.",
        _FORGEASSIST_BODY, related=("overview", "getting-started"),
    )

    # Categories.
    for title, node_types, purpose, flow in _CATEGORIES:
        links = "".join(
            f'<li><a href="forgehelp:module:{nt}">{escape(get_node_spec(nt)["title"])}</a>'
            f' — {escape(node_description(nt))}</li>'
            for nt in node_types
        )
        body = (
            f"<h2>{escape(title)}</h2><p>{purpose}</p>"
            f"<h3>Modules</h3><ul>{links}</ul>"
            f"<h3>Typical flow</h3><p>{flow}</p>"
        )
        topics[f"category:{title}"] = HelpTopic(
            f"category:{title}", title, "category", purpose, body,
            related=tuple(f"module:{nt}" for nt in node_types),
        )

    # Modules (palette members + legacy extras).
    for node_type in list(NODE_SPECS.keys()):
        help_ = _MODULE_HELP.get(node_type)
        if help_ is None:
            continue
        # Bare node names in `related` are shorthand for module: topic ids;
        # entries already containing ":" (category:/model:) are left as-is.
        related = tuple(
            r if ":" in r else f"module:{r}" for r in help_.related
        )
        topics[f"module:{node_type}"] = HelpTopic(
            f"module:{node_type}",
            get_node_spec(node_type)["title"],
            "module",
            node_description(node_type),
            _module_body(node_type, help_),
            related=related,
            example_id=help_.example,
        )

    # Models.
    for module_id, info in MODULES.items():
        help_ = _MODEL_HELP.get(module_id)
        if help_ is None:
            continue
        label = str(info.get("label", module_id))
        summary = f"{label} model family."
        body = f"<h2>{escape(label)}</h2>{help_.body}"
        topics[f"model:{module_id}"] = HelpTopic(
            f"model:{module_id}", label, "model", summary, body, related=help_.related,
        )

    return topics


_TOPICS: dict[str, HelpTopic] = _build_registry()


# ── Public API ────────────────────────────────────────────────────────────────
def topic(topic_id: str) -> HelpTopic | None:
    """Return the HelpTopic for *topic_id*, or None if unknown."""
    return _TOPICS.get(topic_id)


def module_topic_id(node_type: str) -> str:
    return f"module:{node_type}"


def category_topic_id(title: str) -> str:
    return f"category:{title}"


def model_topic_id(module_id: str) -> str:
    return f"model:{module_id}"


def module_topic(node_type: str) -> HelpTopic | None:
    return topic(module_topic_id(node_type))


def category_topic(title: str) -> HelpTopic | None:
    return topic(category_topic_id(title))


def model_topic(module_id: str) -> HelpTopic | None:
    return topic(model_topic_id(module_id))


@dataclass(frozen=True)
class HelpOutlineNode:
    """A node in the Help tab navigation tree."""

    topic_id: str
    title: str
    children: tuple["HelpOutlineNode", ...] = ()


def help_outline() -> list[HelpOutlineNode]:
    """Ordered navigation tree for the Help tab."""
    nodes: list[HelpOutlineNode] = [
        HelpOutlineNode("overview", "Overview"),
        HelpOutlineNode("getting-started", "Build your first pipeline"),
        HelpOutlineNode("forgeassist", "ForgeAssist (assistant)"),
    ]
    category_children: list[HelpOutlineNode] = []
    for title, node_types, _purpose, _flow in _CATEGORIES:
        module_children = tuple(
            HelpOutlineNode(f"module:{nt}", get_node_spec(nt)["title"])
            for nt in node_types
        )
        category_children.append(
            HelpOutlineNode(f"category:{title}", title, module_children)
        )
    # A synthetic non-navigating group header for categories and models.
    nodes.append(HelpOutlineNode("group:modules", "Module Categories", tuple(category_children)))

    model_children = tuple(
        HelpOutlineNode(f"model:{module_id}", str(info.get("label", module_id)))
        for module_id, info in MODULES.items()
    )
    nodes.append(HelpOutlineNode("group:models", "Models", model_children))
    return nodes


def all_topic_ids() -> list[str]:
    return list(_TOPICS.keys())
