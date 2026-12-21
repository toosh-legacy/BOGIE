"""Part schemas, catalog loading, and part lookup.

Every part is a typed Pydantic model. All quantities are SI (kg, m, W, Wh, N*m).
A part belongs to exactly one *slot*; a rover design picks one part per slot.

Slots and how many copies a rover carries:

    wheel, motor   -> one per wheel (count comes from the suspension part)
    everything else -> exactly one

Catalog v2 (phase 10) adds three slots, appended so the first ten keep their order:

    avionics    flight computer: always-on power, compute throughput, temperature
                limits, total-dose tolerance (feeds COLD_SOAK / OVERHEAT / RADIATION_DOSE)
    navigation  hazard cameras / lidar: lets the rover route around rocks and steep
                cells, at the cost of slower stop-and-look autonomous driving
    steering    skid, Ackermann or explicit corner steering: what a heading change costs

A catalog that has no section for a new slot (catalog v1) gets one neutral
``<slot>_none`` part (zero mass and power, no limits), and a design that omits
a new slot is filled with it, so v1 designs keep their hash and their results.

The `power` slot holds both solar arrays and radioisotope generators (MMRTG),
discriminated by `kind`, because Curiosity and Perseverance fly an RTG where the
other rovers fly solar arrays - both answer "where does the energy come from".
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from rover_sim.paths import CATALOG_DIR

Pos = Annotated[float, Field(gt=0)]
NonNeg = Annotated[float, Field(ge=0)]

SLOTS: tuple[str, ...] = (
    "chassis",
    "suspension",
    "wheel",
    "motor",
    "battery",
    "power",
    "mast",
    "arm",
    "heater",
    "comms",
    # phase 10 (catalog v2)
    "avionics",
    "navigation",
    "steering",
)
NEW_SLOTS: tuple[str, ...] = ("avionics", "navigation", "steering")


def none_part_id(slot: str) -> str:
    """Id of the neutral placeholder part for a phase-10 slot."""
    return f"{slot}_none"


PER_WHEEL_SLOTS = frozenset({"wheel", "motor"})


class PartBase(BaseModel):
    """Fields shared by every part."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    source_rover: str
    mass_kg: NonNeg = Field(description="Mass in kg; > 0 except for the neutral <slot>_none placeholders.")
    source: str = Field(description="Citation for the published spec this part is built from.")
    estimated: bool = Field(
        default=False,
        description="True when one or more fields are engineering estimates, not published values.",
    )
    notes: str = Field(default="", description="Reasoning behind estimates; never left silent.")
    synthetic: bool = False
    parents: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _mass_positive(self):
        if self.mass_kg <= 0 and not self.id.endswith("_none"):
            raise ValueError(f"{self.id}: mass_kg must be > 0")
        return self


class Wheel(PartBase):
    """Wheel part: diameter, width, grip and (phase 10) grousers and material."""

    slot: Literal["wheel"] = "wheel"
    diameter_m: Pos
    width_m: Pos
    grip: Annotated[float, Field(gt=0, le=1)] = Field(
        description="Effective traction coefficient on reference regolith (0-1)."
    )
    # phase 10 (used by physics v2; defaults mean "not specified" and keep v1 behaviour)
    grouser_height_m: NonNeg = Field(
        default=0.0, description="Grouser (cleat) height; 0 = derive traction from `grip`."
    )
    grouser_count: Annotated[int, Field(ge=0)] = Field(default=0, description="Grousers around the rim.")
    material: Literal["aluminium", "titanium", "wire_mesh", "rubber", "composite"] = "aluminium"


class Chassis(PartBase):
    """Chassis/body part: envelope dimensions and always-on avionics load."""

    slot: Literal["chassis"] = "chassis"
    length_m: Pos
    width_m: Pos
    height_m: Pos
    avionics_power_w: NonNeg = Field(description="Always-on avionics/idle electrical load.")


class RockerBogie(PartBase):
    """Suspension.

    `kind`: ``rocker_bogie`` (passive differential linkage, MER/MSL/M2020),
    ``independent`` (sprung arms per wheel, Lunokhod) or ``rigid`` (no articulation:
    a fixed frame, the passive baseline). Physics v2 uses the kind for load sharing
    on uneven ground, step-climb push and how much of a one-side bump reaches the body.
    """

    slot: Literal["suspension"] = "suspension"
    kind: Literal["rocker_bogie", "independent", "rigid"]
    wheel_count: Literal[4, 6, 8]
    wheelbase_m: Pos
    track_width_m: Pos
    ground_clearance_m: Pos
    rated_mass_kg: Pos = Field(description="Vehicle mass the linkage was designed to carry.")
    travel_m: NonNeg = Field(default=0.0, description="Vertical wheel travel; 0 = default for the kind (physics v2).")


class Motor(PartBase):
    """Drive actuator, one per wheel. Torque is at the wheel (after gearing)."""

    slot: Literal["motor"] = "motor"
    stall_torque_nm: Pos
    power_w: Pos = Field(description="Electrical draw per motor at rated drive load.")
    max_speed_mps: Pos = Field(description="Rover ground speed at rated load on flat terrain.")


class Battery(PartBase):
    """Battery part: capacity and whether it can be recharged."""

    slot: Literal["battery"] = "battery"
    capacity_wh: Pos
    rechargeable: bool = True


class SolarArray(PartBase):
    """Power part: a solar array (area, efficiency) or an RTG (constant electrical output)."""

    slot: Literal["power"] = "power"
    kind: Literal["solar", "rtg"]
    area_m2: NonNeg = 0.0
    efficiency: Annotated[float, Field(ge=0, lt=1)] = 0.0
    rtg_power_w: NonNeg = 0.0

    @model_validator(mode="after")
    def _kind_consistent(self) -> SolarArray:
        if self.kind == "solar" and (self.area_m2 <= 0 or self.efficiency <= 0):
            raise ValueError("solar array needs area_m2 > 0 and efficiency > 0")
        if self.kind == "rtg" and self.rtg_power_w <= 0:
            raise ValueError("rtg needs rtg_power_w > 0")
        return self


class Mast(PartBase):
    """Mast part: camera head height and camera power."""

    slot: Literal["mast"] = "mast"
    height_m: Pos = Field(description="Camera head height above ground.")
    camera_power_w: NonNeg


class Arm(PartBase):
    """Robotic arm part: reach and power while deployed."""

    slot: Literal["arm"] = "arm"
    reach_m: Pos
    power_w: NonNeg


class Heater(PartBase):
    """Thermal part: electric survival heater and passive radioisotope heater units."""

    slot: Literal["heater"] = "heater"
    power_w: NonNeg = Field(description="Electric survival-heater draw at full duty.")
    rhu_thermal_w: NonNeg = Field(default=0.0, description="Passive radioisotope heat.")


class Comms(PartBase):
    """Communications part: transmit power and data rate."""

    slot: Literal["comms"] = "comms"
    power_w: NonNeg
    data_rate_kbps: Pos


class Avionics(PartBase):
    """Flight computer and its warm box electronics (phase 10)."""

    slot: Literal["avionics"] = "avionics"
    power_w: NonNeg = Field(description="Always-on draw, added to the chassis bus load.")
    compute_mips: NonNeg = Field(
        description="Throughput; scales autonomous-navigation image processing (RAD750 ~ 200-400)."
    )
    min_temp_c: float | None = Field(
        default=None, description="Survival minimum; tightens the mission's electronics_min_c."
    )
    max_temp_c: float | None = Field(
        default=None, description="Operating maximum; tightens the mission's electronics_max_c."
    )
    radiation_tolerance_krad: float | None = Field(
        default=None, gt=0, description="Total dose; tightens the mission's tolerance."
    )


class Navigation(PartBase):
    """Hazard sensing for autonomous driving (phase 10)."""

    slot: Literal["navigation"] = "navigation"
    kind: Literal["blind", "teleop", "stereo", "lidar"]
    power_w: NonNeg = Field(description="Draw while driving (cameras/lidar + their share of processing).")
    hazard_range_m: NonNeg = Field(description="How far ahead hazards are mapped per look.")
    avoid_fraction: Annotated[float, Field(ge=0, le=1)] = Field(
        description="Share of untraversable rocks/cells it routes around."
    )
    processing_s: NonNeg = Field(description="Stop-and-look time per step at 300 MIPS (scaled by the avionics).")


class Steering(PartBase):
    """Steering actuators (phase 10). Mass is the total for all actuators."""

    slot: Literal["steering"] = "steering"
    kind: Literal["skid", "ackermann", "explicit"]
    steered_wheels: Annotated[int, Field(ge=0)] = 0
    power_w: NonNeg = Field(default=0.0, description="Draw per steering actuator while turning.")
    turn_rate_deg_s: NonNeg = Field(default=0.0, description="Point-turn yaw rate (explicit steering).")


Part = Annotated[
    Wheel
    | Chassis
    | RockerBogie
    | Motor
    | Battery
    | SolarArray
    | Mast
    | Arm
    | Heater
    | Comms
    | Avionics
    | Navigation
    | Steering,
    Field(discriminator="slot"),
]
PartAdapter: TypeAdapter[Part] = TypeAdapter(Part)

SLOT_TYPES: dict[str, type[PartBase]] = {
    "wheel": Wheel,
    "chassis": Chassis,
    "suspension": RockerBogie,
    "motor": Motor,
    "battery": Battery,
    "power": SolarArray,
    "mast": Mast,
    "arm": Arm,
    "heater": Heater,
    "comms": Comms,
    "avionics": Avionics,
    "navigation": Navigation,
    "steering": Steering,
}

# Neutral placeholders: no mass, no power, no limits (physics v2 treats blind + skid as the
# v1 lumped behaviour). Injected into catalogs that do not define the slot.
_NONE_SOURCE = "neutral placeholder: the slot did not exist before catalog v2"
NONE_PARTS: dict[str, PartBase] = {}


# --------------------------------------------------------------------------- catalog


class RoverReconstruction(BaseModel):
    """A real flown rover expressed as one part id per slot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    published_mass_kg: Pos
    mass_source: str
    parts: dict[str, str]
    notes: str = ""


class Catalog:
    """All parts available to the search, indexed by slot, plus real-rover reconstructions."""

    def __init__(
        self,
        parts: list[PartBase],
        rovers: list[RoverReconstruction] | None = None,
        version: str = "unversioned",
    ):
        self.version = version
        self.rovers: dict[str, RoverReconstruction] = {r.id: r for r in (rovers or [])}
        self._by_id: dict[str, PartBase] = {}
        self.by_slot: dict[str, list[PartBase]] = {s: [] for s in SLOTS}
        for p in parts:
            if p.id in self._by_id:
                raise ValueError(f"duplicate part id {p.id!r}")
            self._by_id[p.id] = p
            self.by_slot[p.slot].append(p)
        for r in self.rovers.values():
            missing = set(SLOTS) - set(r.parts)
            if missing:
                raise ValueError(f"rover {r.id} missing slots {sorted(missing)}")
            for slot, pid in r.parts.items():
                part = self.get(pid)
                if part.slot != slot:
                    raise ValueError(f"rover {r.id}: part {pid} is a {part.slot}, not a {slot}")

    def get(self, part_id: str) -> PartBase:
        """Part by id; raises ``KeyError`` naming the unknown id."""
        try:
            return self._by_id[part_id]
        except KeyError:
            raise KeyError(f"unknown part id {part_id!r}") from None

    def __contains__(self, part_id: str) -> bool:
        return part_id in self._by_id

    def __len__(self) -> int:
        return len(self._by_id)

    @property
    def parts(self) -> list[PartBase]:
        """Every part in the catalog."""
        return list(self._by_id.values())

    def slot_ids(self, slot: str) -> list[str]:
        """Part ids of one slot, in catalog order."""
        return [p.id for p in self.by_slot[slot]]

    def real(self, slot: str) -> list[PartBase]:
        """Non-synthetic (flown or cited) parts of one slot."""
        return [p for p in self.by_slot[slot] if not p.synthetic]

    def with_parts(self, extra: list[PartBase], version_suffix: str = "") -> Catalog:
        """New catalog with additional parts (e.g. synthetic variants)."""
        v = self.version + (f"+{version_suffix}" if version_suffix else "")
        return Catalog(self.parts + list(extra), list(self.rovers.values()), v)


def _none_parts() -> dict[str, PartBase]:
    if not NONE_PARTS:
        common = dict(name="(none)", source_rover="-", mass_kg=0.0, source=_NONE_SOURCE, synthetic=False)
        NONE_PARTS["avionics"] = Avionics(id=none_part_id("avionics"), power_w=0.0, compute_mips=300.0, **common)
        NONE_PARTS["navigation"] = Navigation(
            id=none_part_id("navigation"),
            kind="blind",
            power_w=0.0,
            hazard_range_m=0.0,
            avoid_fraction=0.0,
            processing_s=0.0,
            **common,
        )
        NONE_PARTS["steering"] = Steering(id=none_part_id("steering"), kind="skid", **common)
    return NONE_PARTS


def _version_of(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


DEFAULT_CATALOG = "v2"


def load_catalog(version: str = DEFAULT_CATALOG, root: Path | None = None) -> Catalog:
    """Load the real-rover parts catalog from `catalog/<version>/`.

    The catalog version string is `<version>@<content hash>`, so any edit to a
    catalog file yields a new version recorded with every run.
    """
    base = (root or CATALOG_DIR) / version
    part_file = base / "parts.yaml"
    rover_file = base / "rovers.yaml"
    raw = yaml.safe_load(part_file.read_text(encoding="utf-8"))
    parts: list[PartBase] = []
    for slot, items in raw.items():
        if slot not in SLOT_TYPES:
            raise ValueError(f"unknown slot section {slot!r} in {part_file}")
        for item in items:
            parts.append(
                SLOT_TYPES[slot].model_validate({**item, "slot": SLOT_TYPES[slot].model_fields["slot"].default})
            )
    for slot in NEW_SLOTS:  # pre-v2 catalogs: one neutral part per missing slot
        if slot not in raw:
            parts.append(_none_parts()[slot])
    rovers_raw = yaml.safe_load(rover_file.read_text(encoding="utf-8"))
    for r in rovers_raw:
        for slot in NEW_SLOTS:
            r.setdefault("parts", {}).setdefault(slot, none_part_id(slot))
    rovers = [RoverReconstruction.model_validate(r) for r in rovers_raw]
    return Catalog(parts, rovers, f"{version}@{_version_of([part_file, rover_file])}")
