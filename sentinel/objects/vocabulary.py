"""The objects AI Sentinel looks for, what kind of thing each one is, and how an interaction with it is
put into words.

The list lives in objects.txt (one name per line), so it can be changed without touching code. Every
name gets one of the categories below from keyword rules (categorize()). The category, not the
individual object, decides how a person interacts with it:

- hands: a wrist on or next to the object (a machine, a tool, a box...);
- hips: the hips on the object (a chair: sitting);
- holding: a small object found in a person's hands (a wrench, a caliper, a part);
- looking: the face pointing at it (only machines, control panels and computers, where watching is
  part of the job).

The words ("operating the CNC lathe machine", "measuring with the vernier caliper") come from the
category and the kind of contact. They say what the body and the object looked like, not which task
was done. No Streamlit imports and no model.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "objects.txt"

# Kinds of interaction.
HANDS_ON = "hands_on"  # a wrist on or next to the object
HOLDING = "holding"  # the object was found in the person's hands
LOOKING = "looking"  # facing the object, hands not on it
SITTING = "sitting"  # the hips on the object (a chair)

KIND_LABELS = {HANDS_ON: "Hands on", HOLDING: "Holding", LOOKING: "Looking at", SITTING: "Sitting on"}


@dataclass(frozen=True)
class Category:
    key: str
    name: str
    verb: str  # "operating" -> "operating the CNC lathe machine"
    look_verb: str | None  # None: looking at it is not recorded
    handheld: bool  # small enough to be carried or held: looked for in the hands
    work: bool  # hands on it count as hands at work for the behaviour cues
    body: str = "hands"  # "hands" or "hips"


CATEGORIES: dict[str, Category] = {
    c.key: c
    for c in (
        Category("machine", "Machine", "operating", "watching", False, True),
        Category("control", "Control panel / switchgear", "operating", "looking at", False, True),
        Category("computer", "Computer", "using", "looking at", False, True),
        Category("measuring", "Measuring instrument", "measuring with", None, True, True),
        Category("hand_tool", "Hand tool", "using", None, True, True),
        Category("workstation", "Workstation / fixture", "working at", None, False, True),
        Category("handling", "Material handling equipment", "operating", None, False, True),
        Category("container", "Container / packaging", "handling", None, True, True),
        Category("material", "Material / part", "handling", None, True, True),
        Category("utility", "Plant equipment", "working on", None, False, True),
        Category("safety", "Safety equipment", "using", None, True, False),
        Category("seat", "Seat", "sitting on", None, False, False, body="hips"),
        Category("other", "Other", "handling", None, True, False),
    )
}

# Names whose category the keyword rules would get wrong.
_EXACT = {
    "chair": "seat",
    "bench grinder": "machine",
    "angle grinder": "hand_tool",
    "laser cutting equipment": "machine",
    "barcode scanner": "hand_tool",
    "pipeline": "utility",
    "gas cylinder": "utility",
    "tool trolley": "workstation",  # tools are picked from it; a "trolley" alone is pushed
    "weighing scale": "workstation",
}

# Checked in this order; the first category with a matching keyword (a whole word or phrase) wins.
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("control", ("control panel", "plc panel", "human-machine interface", "push button", "emergency stop",
                 "electrical cabinet", "distribution board", "circuit breaker", "indicator light", "signal tower")),
    ("safety", ("fire", "smoke detector", "first aid", "safety", "sign", "spill kit", "eye wash", "emergency shower")),
    ("computer", ("computer", "laptop", "monitor", "keyboard", "mouse", "label printer", "tv")),
    ("measuring", ("caliper", "micrometer", "gauge", "dial indicator", "measuring tape", "ruler")),
    ("handling", ("forklift", "pallet truck", "pallet jack", "reach truck", "crane", "hoist", "lifting hook",
                  "trolley", "hand truck")),
    ("workstation", ("workbench", "table", "desk", "cabinet", "rack", "vice", "jig", "fixture", "chuck")),
    ("machine", ("machine", "machining centre", "machining center", "lathe", "press", "cnc router", "robot",
                 "robotic arm", "conveyor", "conveyor belt", "assembly line", "hopper", "grinder")),
    ("hand_tool", ("wrench", "spanner", "screwdriver", "allen key", "hex key", "pliers", "hammer", "mallet",
                   "chisel", "file", "saw", "hacksaw", "drill", "torch", "clamp", "bit", "end mill", "cutter",
                   "cutting tool", "tool holder", "blade", "grinding wheel", "electrode", "welding rod",
                   "welding wire", "tape dispenser", "scissors", "knife", "helmet", "scanner")),
    ("utility", ("motor", "power supply", "transformer", "relay", "battery", "cable", "sensor", "switch", "hose",
                 "cylinder", "pump", "cooling tower", "chiller", "fan", "duct", "dust collector", "fume extractor",
                 "tank", "compressor")),
    ("container", ("pallet", "bin", "container", "box", "carton", "bag", "drum", "barrel", "bucket", "bottle",
                   "cup", "crate")),
    ("material", ("material", "part", "workpiece", "sheet", "plate", "rod", "pipe", "bar", "block", "component", "product", "scrap",
                  "granules", "pellets", "board", "roll", "fastener", "nut", "bolt", "screw", "washer", "rivet",
                  "spring", "bearing", "gear", "shaft", "mould", "mold", "die", "film", "wrap", "tape", "label",
                  "book")),
)

# Things people look at but do not work on with their hands: a wrist "on" one in the picture is a hand
# in front of it (or behind it), never contact.
_LOOK_ONLY = {
    "computer monitor", "monitor", "tv", "screen", "indicator light", "signal tower light", "smoke detector",
    "fire alarm", "warning sign", "restricted-area sign", "safety mirror", "cooling tower", "ventilation duct",
    "exhaust fan", "cable tray",
}

# Whole descriptions for names where "<verb> the <name>" reads badly.
_DESCRIPTIONS = {
    ("keyboard", HANDS_ON): "typing on the keyboard",
    ("computer mouse", HANDS_ON): "using the mouse",
    ("welding helmet", HOLDING): "holding the welding helmet",
    ("tool holder", HANDS_ON): "handling the tool holder",
    ("tool holder", HOLDING): "handling the tool holder",
    ("trolley", HANDS_ON): "pushing the trolley",
    ("hopper", HANDS_ON): "loading the hopper",
    ("weighing scale", HANDS_ON): "weighing on the scale",
    ("tool trolley", HANDS_ON): "taking tools from the tool trolley",
}

# Pretrained COCO classes used when the open-vocabulary model cannot be loaded: COCO name -> our name.
COCO_FALLBACK = {
    "keyboard": "Keyboard",
    "laptop": "Laptop",
    "mouse": "Computer mouse",
    "tv": "Computer monitor",
    "chair": "chair",
    "scissors": "Scissors",
    "knife": "Knife",
    "bottle": "Bottle",
    "cup": "Cup",
    "book": "Book",
}


def _words(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9-]+", " ", text.lower()).strip() + " "


@lru_cache(maxsize=4096)
def categorize(label: str) -> str:
    """The category key of an object name (see CATEGORIES); "other" when no rule matches."""
    name = label.strip().lower()
    if name in _EXACT:
        return _EXACT[name]
    words = _words(name)
    for category, keywords in _RULES:
        for keyword in keywords:
            # whole words only, so "duct" does not match "product" nor "drill" "drilling"
            if _words(keyword) in words or _words(keyword + "s") in words:
                return category
    return "other"


def touchable(label: str) -> bool:
    """False for things that are looked at, not handled (monitors, indicator lights, signs)."""
    return label.strip().lower() not in _LOOK_ONLY and category_of(label).body == "hands"


def category_of(label: str) -> Category:
    return CATEGORIES[categorize(label)]


def display_name(label: str) -> str:
    """The name as it reads inside a sentence: "Electric drill" -> "electric drill", while names that
    start with an abbreviation ("CNC lathe machine", "PLC panel") keep their capitals."""
    label = label.strip()
    first = label.split(" ", 1)[0]
    if len(first) > 1 and any(ch.isupper() for ch in first[1:]):
        return label
    return label[:1].lower() + label[1:]


def describe(label: str, kind: str) -> str:
    """What the person was seen doing with this object, e.g. "operating the CNC lathe machine"."""
    special = _DESCRIPTIONS.get((label.strip().lower(), kind))
    if special:
        return special
    category = category_of(label)
    name = display_name(label)
    if kind == LOOKING:
        return f"{category.look_verb or 'looking at'} the {name}"
    if kind == SITTING:
        return f"sitting on the {name}"
    if kind == HOLDING and category.key in ("container", "material", "other"):
        return f"carrying the {name}"
    return f"{category.verb} the {name}"


@dataclass(frozen=True)
class Vocabulary:
    labels: tuple[str, ...]

    @property
    def fingerprint(self) -> str:
        """Short hash of the list: names the model file built for it."""
        return hashlib.sha1("\n".join(self.labels).encode("utf-8")).hexdigest()[:10]

    def handheld_labels(self) -> tuple[str, ...]:
        return tuple(label for label in self.labels if category_of(label).handheld)


def parse_vocabulary(text: str) -> Vocabulary:
    """One name per line; blank lines and lines starting with # are ignored; repeated names (ignoring
    case and spaces) are kept once, in their first spelling."""
    labels: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        name = " ".join(line.split())
        if not name or name.startswith("#"):
            continue
        key = name.lower()
        if key not in seen:
            seen.add(key)
            labels.append(name)
    return Vocabulary(tuple(labels))


def load_vocabulary(path: str | Path | None = None) -> Vocabulary:
    return parse_vocabulary(Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))
