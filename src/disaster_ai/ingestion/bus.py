"""Publish/subscribe transport: in-process by default, MQTT as an optional adapter."""

from collections import defaultdict
from typing import Callable, Protocol

Handler = Callable[[str, str], None]  # (topic, payload)


class Bus(Protocol):
    def publish(self, topic: str, payload: str) -> None: ...

    def subscribe(self, pattern: str, handler: Handler) -> None: ...


def topic_matches(pattern: str, topic: str) -> bool:
    """MQTT wildcard rules: ``+`` is one level, ``#`` is the rest (last position only)."""
    p, t = pattern.split("/"), topic.split("/")
    for i, part in enumerate(p):
        if part == "#":
            return i == len(p) - 1
        if i >= len(t) or part not in ("+", t[i]):
            return False
    return len(p) == len(t)


class LocalBus:
    """Synchronous in-process bus."""

    def __init__(self):
        self._handlers: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, pattern: str, handler: Handler) -> None:
        self._handlers[pattern].append(handler)

    def publish(self, topic: str, payload: str) -> None:
        for pattern, handlers in self._handlers.items():
            if topic_matches(pattern, topic):
                for handler in handlers:
                    handler(topic, payload)


class MqttBus:
    """Same interface over an MQTT broker (needs the ``mqtt`` extra: paho-mqtt >= 2).

    ``client`` may be injected; otherwise a paho client is created and connected.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 1883, client=None):
        self._handlers: list[tuple[str, Handler]] = []
        if client is None:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            client.on_message, client.on_connect = self._on_message, self._on_connect
            client.connect(host, port)
            client.loop_start()
        else:
            client.on_message, client.on_connect = self._on_message, self._on_connect
        self.client = client

    def _on_connect(self, client, _userdata, _flags, _reason, _properties) -> None:
        """Subscribe again: the broker forgets a clean session when the connection drops."""
        for pattern, _ in self._handlers:
            client.subscribe(pattern, qos=1)

    def _on_message(self, _client, _userdata, message) -> None:
        payload = message.payload.decode("utf-8", errors="replace")
        for pattern, handler in self._handlers:
            if topic_matches(pattern, message.topic):
                handler(message.topic, payload)

    def subscribe(self, pattern: str, handler: Handler) -> None:
        self._handlers.append((pattern, handler))
        self.client.subscribe(pattern, qos=1)

    def publish(self, topic: str, payload: str) -> None:
        self.client.publish(topic, payload, qos=1)

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()
