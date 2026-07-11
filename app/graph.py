from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class SubjectNode:
    name: str
    count: int = 1
    attributes: list[str] = field(default_factory=list)


@dataclass
class ActionEdge:
    subject: str
    action: str
    target: Optional[str] = None
    timestamp: Optional[float] = None


@dataclass
class EnvironmentNode:
    setting: str = ""
    indoor: Optional[bool] = None
    weather: Optional[str] = None
    lighting: str = "unknown"


@dataclass
class ObservationGraph:
    subjects: dict[str, SubjectNode] = field(default_factory=dict)
    actions: list[ActionEdge] = field(default_factory=list)
    environment: EnvironmentNode = field(default_factory=EnvironmentNode)
    objects: dict[str, int] = field(default_factory=dict)
    ocr_text: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    transcript: str = ""
    camera: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_vision_result(cls, data: dict) -> ObservationGraph:
        graph = cls()

        for subj in data.get("subjects", []):
            name = subj.get("name", "unknown")
            graph.subjects[name] = SubjectNode(
                name=name,
                count=subj.get("count", 1),
                attributes=subj.get("attributes", []),
            )

        for act in data.get("actions", []):
            graph.actions.append(ActionEdge(
                subject=act.get("subject", "unknown"),
                action=act.get("action", ""),
                target=act.get("target"),
            ))

        env = data.get("environment", {})
        graph.environment = EnvironmentNode(
            setting=env.get("setting", ""),
            indoor=env.get("indoor"),
            weather=env.get("weather"),
            lighting=env.get("lighting", "unknown"),
        )

        for obj in data.get("objects", []):
            graph.objects[obj["name"]] = obj.get("count", 1)

        graph.ocr_text = data.get("ocr_text", [])
        graph.events = data.get("events", [])
        graph.camera = data.get("camera", {})

        return graph

    def merge(self, other: ObservationGraph) -> None:
        for name, node in other.subjects.items():
            if name in self.subjects:
                self.subjects[name].count = max(self.subjects[name].count, node.count)
                self.subjects[name].attributes = list(set(
                    self.subjects[name].attributes + node.attributes
                ))
            else:
                self.subjects[name] = node

        self.actions.extend(other.actions)

        env = other.environment
        if env.setting and not self.environment.setting:
            self.environment.setting = env.setting
        if env.indoor is not None and self.environment.indoor is None:
            self.environment.indoor = env.indoor
        if env.weather and not self.environment.weather:
            self.environment.weather = env.weather
        if env.lighting != "unknown" and self.environment.lighting == "unknown":
            self.environment.lighting = env.lighting

        for name, count in other.objects.items():
            self.objects[name] = self.objects.get(name, 0) + count

        self.ocr_text.extend([t for t in other.ocr_text if t not in self.ocr_text])
        self.events.extend(other.events)

        if other.camera and not self.camera:
            self.camera = other.camera

    def to_canonical_json(self) -> dict[str, Any]:
        return {
            "subjects": [
                {"name": n.name, "count": n.count, "attributes": n.attributes}
                for n in self.subjects.values()
            ],
            "actions": [
                {"subject": a.subject, "action": a.action, "target": a.target}
                for a in self.actions
            ],
            "environment": {
                "setting": self.environment.setting,
                "indoor": self.environment.indoor,
                "weather": self.environment.weather,
                "lighting": self.environment.lighting,
            },
            "objects": [{"name": k, "count": v} for k, v in self.objects.items()],
            "ocr_text": self.ocr_text,
            "events": self.events,
            "camera": self.camera,
            "transcript": self.transcript,
        }
