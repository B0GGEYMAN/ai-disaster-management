"""Publish/subscribe transport: in-process by default, MQTT as an optional adapter."""

import logging
from collections import defaultdict
from typing import Callable, Protocol

THIS_COMPUTER = ("127.0.0.1", "::1", "localhost")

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

    ``client`` may be injected; otherwise a paho client is created and connected. ``ca_file`` holds
    the certificate that the broker's own one is checked against, and turns on TLS. A broker on another
    computer is refused without it, because anybody on the way could read and change the messages.
    """

    def __init__(self, host: str = "127.0.0.1", port: int | None = None, username: str | None = None,
                 password: str | None = None, ca_file: str | None = None, client=None):
        self._handlers: list[tuple[str, Handler]] = []
        if client is None:
            if host not in THIS_COMPUTER and not ca_file:
                raise ValueError(f"MQTT broker {host} is not on this computer: needs a ca_file for TLS")
            import paho.mqtt.client as mqtt

            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            if ca_file:
                client.tls_set(ca_certs=ca_file)
            if username:
                client.username_pw_set(username, password)
            client.on_message, client.on_connect = self._on_message, self._on_connect
            client.connect(host, port or (8883 if ca_file else 1883))
            client.loop_start()
        else:
            client.on_message, client.on_connect = self._on_message, self._on_connect
        self.client = client

    def _on_connect(self, client, _userdata, _flags, reason, _properties) -> None:
        """Subscribe again: the broker forgets a clean session when the connection drops."""
        if reason != 0:
            logging.getLogger(__name__).error("MQTT broker refused the connection: %s", reason)
            return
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
