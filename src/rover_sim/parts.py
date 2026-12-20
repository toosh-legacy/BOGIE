"""Part schemas, catalog loading, and part lookup.

Every part is a typed Pydantic model. All quantities are SI (kg, m, W, Wh, N*m).
A part belongs to exactly one *slot*; a rover design picks one part per slot.

Slots and how many copies a rover carries:

    wheel, motor   -> one per wheel (count comes from the suspension part)
    everything else -> exactly one

The `power` slot holds both solar arrays and radioisotope generators (MMRTG),
discriminated by `kind`, because Curiosity and Perseverance fly an RTG where the
other rovers fly solar arrays - both answer "where does the energy come from".
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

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
)

PER_WHEEL_SLOTS = frozenset({"wheel", "motor"})


class PartBase(BaseModel):
    """Fields shared by every part."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    source_rover: str
    mass_kg: Pos
    source: str = Field(description="Citation for the published spec this part is built from.")
    estimated: bool = Field(
        default=False,
        description="True when one or more fields are engineering estimates, not published values.",
    )
    notes: str = Field(default="", description="Reasoning behind estimates; never left silent.")
    synthetic: bool = False
    parents: tuple[str, ...] = ()


class Wheel(PartBase):
    slot: Literal["wheel"] = "wheel"
    diameter_m: Pos
    width_m: Pos
    grip: Annotated[float, Field(gt=0, le=1)] = Field(
        description="Effective traction coefficient on reference regolith (0-1)."
    )


class Chassis(PartBase):
    slot: Literal["chassis"] = "chassis"
    length_m: Pos
    width_m: Pos
    height_m: Pos
    avionics_power_w: NonNeg = Field(description="Always-on avionics/idle electrical load.")


class RockerBogie(PartBase):
    """Suspension. `kind` covers rocker-bogie and Lunokhod-style independent suspension."""

    slot: Literal["suspension"] = "suspension"
    kind: Literal["rocker_bogie", "independent"]
    wheel_count: Literal[4, 6, 8]
    wheelbase_m: Pos
    track_width_m: Pos
    ground_clearance_m: Pos
    rated_mass_kg: Pos = Field(description="Vehicle mass the linkage was designed to carry.")


class Motor(PartBase):
    """Drive actuator, one per wheel. Torque is at the wheel (after gearing)."""

    slot: Literal["motor"] = "motor"
    stall_torque_nm: Pos
    power_w: Pos = Field(description="Electrical draw per motor at rated drive load.")
    max_speed_mps: Pos = Field(description="Rover ground speed at rated load on flat terrain.")


class Battery(PartBase):
    slot: Literal["battery"] = "battery"
    capacity_wh: Pos
    rechargeable: bool = True


class SolarArray(PartBase):
    slot: Literal["power"] = "power"
    kind: Literal["solar", "rtg"]
    area_m2: NonNeg = 0.0
    efficiency: Annotated[float, Field(ge=0, lt=1)] = 0.0
    rtg_power_w: NonNeg = 0.0

    @model_validator(mode="after")
    def _kind_consistent(self) -> "SolarArray":
        if self.kind == "solar" and (self.area_m2 <= 0 or self.efficiency <= 0):
            raise ValueError("solar array needs area_m2 > 0 and efficiency > 0")
        if self.kind == "rtg" and self.rtg_power_w <= 0:
            raise ValueError("rtg needs rtg_power_w > 0")
        return self


class Mast(PartBase):
    slot: Literal["mast"] = "mast"
    height_m: Pos = Field(description="Camera head height above ground.")
    camera_power_w: NonNeg


class Arm(PartBase):
    slot: Literal["arm"] = "arm"
    reach_m: Pos
    power_w: NonNeg


class Heater(PartBase):
    slot: Literal["heater"] = "heater"
    power_w: NonNeg = Field(description="Electric survival-heater draw at full duty.")
    rhu_thermal_w: NonNeg = Field(default=0.0, description="Passive radioisotope heat.")


class Comms(PartBase):
    slot: Literal["comms"] = "comms"
    power_w: NonNeg
    data_rate_kbps: Pos


Part = Annotated[
    Union[Wheel, Chassis, RockerBogie, Motor, Battery, SolarArray, Mast, Arm, Heater, Comms],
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
}


# --------------------------------------------------------------------------- catalog

CATALOG_DIR = Path(__file__).resolve().parents[2] / "catalog"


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
        return list(self._by_id.values())

    def slot_ids(self, slot: str) -> list[str]:
        return [p.id for p in self.by_slot[slot]]

    def real(self, slot: str) -> list[PartBase]:
        return [p for p in self.by_slot[slot] if not p.synthetic]

    def with_parts(self, extra: list[PartBase], version_suffix: str = "") -> "Catalog":
        """New catalog with additional parts (e.g. synthetic variants)."""
        v = self.version + (f"+{version_suffix}" if version_suffix else "")
        return Catalog(self.parts + list(extra), list(self.rovers.values()), v)


def _version_of(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def load_catalog(version: str = "v1", root: Path | None = None) -> Catalog:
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
            parts.append(SLOT_TYPES[slot].model_validate({**item, "slot": SLOT_TYPES[slot].model_fields["slot"].default}))
    rovers_raw = yaml.safe_load(rover_file.read_text(encoding="utf-8"))
    rovers = [RoverReconstruction.model_validate(r) for r in rovers_raw]
    return Catalog(parts, rovers, f"{version}@{_version_of([part_file, rover_file])}")


def part_to_json(part: PartBase) -> str:
    return part.model_dump_json()


def parts_digest(parts: list[PartBase]) -> str:
    blob = json.dumps([p.model_dump(mode="json") for p in parts], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]
