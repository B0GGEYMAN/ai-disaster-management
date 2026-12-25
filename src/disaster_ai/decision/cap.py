"""Common Alerting Protocol 1.2 messages (OASIS). Always issued with status Exercise."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..config import LEVELS

NS = "urn:oasis:names:tc:emergency:cap:1.2"
SENDER = "demo@disaster-ai.invalid"
NOTE = "EXERCISE. Simulated data from a reference implementation. No action is required."

_CATEGORY = {"flood": "Met", "wildfire": "Fire", "earthquake": "Geo"}
_EVENT = {"flood": "River flood", "wildfire": "Wildfire", "earthquake": "Earthquake shaking"}
_BY_LEVEL = {  # level: (urgency, severity, certainty)
    1: ("Future", "Minor", "Possible"),
    2: ("Expected", "Moderate", "Possible"),
    3: ("Immediate", "Severe", "Likely"),
}
_RESPONSE = {
    ("flood", 3): "Evacuate", ("wildfire", 3): "Evacuate", ("earthquake", 3): "Shelter",
    ("earthquake", 2): "Shelter",
}
_ENUMS = {
    "status": {"Actual", "Exercise", "System", "Test", "Draft"},
    "msgType": {"Alert", "Update", "Cancel", "Ack", "Error"},
    "scope": {"Public", "Restricted", "Private"},
    "category": {"Geo", "Met", "Safety", "Security", "Rescue", "Fire", "Health", "Env",
                 "Transport", "Infra", "CBRNE", "Other"},
    "responseType": {"Shelter", "Evacuate", "Prepare", "Execute", "Avoid", "Monitor", "Assess",
                     "AllClear", "None"},
    "urgency": {"Immediate", "Expected", "Future", "Past", "Unknown"},
    "severity": {"Extreme", "Severe", "Moderate", "Minor", "Unknown"},
    "certainty": {"Observed", "Likely", "Possible", "Unlikely", "Unknown"},
}
_ALERT_REQUIRED = ("identifier", "sender", "sent", "status", "msgType", "scope")
_INFO_REQUIRED = ("category", "event", "urgency", "severity", "certainty")
# Element order is fixed by the CAP schema's xs:sequence
_ALERT_ORDER = ("identifier", "sender", "sent", "status", "msgType", "source", "scope",
                "restriction", "addresses", "code", "note", "references", "incidents", "info")
_INFO_ORDER = ("language", "category", "event", "responseType", "urgency", "severity",
               "certainty", "audience", "eventCode", "effective", "onset", "expires",
               "senderName", "headline", "description", "instruction", "web", "contact",
               "parameter", "resource", "area")


@dataclass
class Area:
    description: str
    circles: list[tuple[float, float, float]] = field(default_factory=list)  # lat, lon, km
    polygons: list[list[tuple[float, float]]] = field(default_factory=list)  # closed, lat/lon


@dataclass
class Alert:
    identifier: str
    hazard: str
    level: int
    sent: datetime
    expires: datetime
    headline: str
    description: str
    instruction: str
    area: Area
    parameters: dict[str, str] = field(default_factory=dict)


def cap_time(t: datetime) -> str:
    """CAP needs a numeric offset; 'Z' is not allowed and UTC is written -00:00."""
    if t.tzinfo is None:
        raise ValueError("CAP times need a time zone")
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S-00:00")


def to_xml(alert: Alert) -> str:
    ET.register_namespace("", NS)

    def add(parent, tag, text=None):
        node = ET.SubElement(parent, f"{{{NS}}}{tag}")
        node.text = text
        return node

    root = ET.Element(f"{{{NS}}}alert")
    for tag, text in (("identifier", alert.identifier), ("sender", SENDER),
                      ("sent", cap_time(alert.sent)), ("status", "Exercise"),
                      ("msgType", "Alert"), ("scope", "Public"), ("note", NOTE)):
        add(root, tag, text)
    urgency, severity, certainty = _BY_LEVEL[alert.level]
    info = add(root, "info")
    for tag, text in (
        ("language", "en"), ("category", _CATEGORY[alert.hazard]),
        ("event", _EVENT[alert.hazard]),
        ("responseType", _RESPONSE.get((alert.hazard, alert.level),
                                       "Prepare" if alert.level > 1 else "Monitor")),
        ("urgency", urgency), ("severity", severity), ("certainty", certainty),
        ("effective", cap_time(alert.sent)), ("expires", cap_time(alert.expires)),
        ("senderName", "AI in Disaster Management demo"), ("headline", alert.headline),
        ("description", alert.description), ("instruction", alert.instruction),
    ):
        add(info, tag, text)
    for name, value in {"alertLevel": LEVELS[alert.level], **alert.parameters}.items():
        parameter = add(info, "parameter")
        add(parameter, "valueName", name)
        add(parameter, "value", str(value))
    area = add(info, "area")
    add(area, "areaDesc", alert.area.description)
    for polygon in alert.area.polygons:
        add(area, "polygon", " ".join(f"{lat:.4f},{lon:.4f}" for lat, lon in polygon))
    for lat, lon, km in alert.area.circles:
        add(area, "circle", f"{lat:.4f},{lon:.4f} {km:g}")
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def check(xml: str) -> list[str]:
    """Structural problems against the CAP 1.2 rules used here (not a full XSD validation)."""
    root = ET.fromstring(xml)
    if root.tag != f"{{{NS}}}alert":
        return ["root element is not a CAP 1.2 alert"]
    problems = []

    def names(node):
        return [c.tag.split("}")[1] for c in node]

    def ordered(node, order, label):
        ranks = [order.index(n) for n in names(node) if n in order]
        if ranks != sorted(ranks):
            problems.append(f"{label}: elements out of order")

    def required(node, tags, label):
        problems.extend(f"{label}: missing {t}" for t in tags
                        if not (node.findtext(f"{{{NS}}}{t}") or "").strip())

    required(root, _ALERT_REQUIRED, "alert")
    ordered(root, _ALERT_ORDER, "alert")
    for text in (root.findtext(f"{{{NS}}}identifier"), root.findtext(f"{{{NS}}}sender")):
        if text and any(ch in text for ch in " ,<&"):
            problems.append(f"alert: forbidden character in {text!r}")
    for info in root.iter(f"{{{NS}}}info"):
        required(info, _INFO_REQUIRED, "info")
        ordered(info, _INFO_ORDER, "info")
    for node in root.iter():
        tag = node.tag.split("}")[1]
        if tag in _ENUMS and node.text not in _ENUMS[tag]:
            problems.append(f"{tag}: {node.text!r} is not a CAP value")
        if tag in ("sent", "effective", "expires", "onset"):
            if datetime.fromisoformat(node.text).tzinfo is None or node.text.endswith("Z"):
                problems.append(f"{tag}: needs a numeric UTC offset")
        if tag == "polygon":
            pts = node.text.split()
            if len(pts) < 4 or pts[0] != pts[-1]:
                problems.append("polygon: needs at least 4 points and must be closed")
    return problems
