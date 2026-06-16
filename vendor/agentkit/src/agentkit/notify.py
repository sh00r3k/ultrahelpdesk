"""Alert publishing over the shared RabbitMQ → Telegram microservice.

By convention, agents never call the Telegram Bot API directly. They
publish a structured alert to the `agent.alerts` topic exchange; a forwarder
bridges it to the Telegram microservice. Routing key = severity, so consumers
can subscribe selectively (e.g. only `*.critical`).

Keep payloads small and structured — the forwarder formats the human message.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal

from agentkit.observability import get_logger

log = get_logger("agentkit.notify")

Severity = Literal["info", "warning", "critical"]
EXCHANGE = "agent.alerts"


@dataclass
class Alert:
    agent: str
    severity: Severity
    title: str
    body: str
    # Stable key for dedup/grouping on the consumer side (e.g. incident id).
    dedup_key: str | None = None
    url: str | None = None
    meta: dict | None = None


async def publish_alert(rabbitmq_url: str, alert: Alert) -> None:
    """Publish one alert to the topic exchange. Best-effort: logs and re-raises
    so the caller can decide whether a failed alert should fail the run."""
    import aio_pika

    conn = await aio_pika.connect_robust(rabbitmq_url)
    try:
        channel = await conn.channel()
        exchange = await channel.declare_exchange(
            EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True
        )
        routing_key = f"{alert.agent}.{alert.severity}"
        message = aio_pika.Message(
            body=json.dumps(asdict(alert)).encode(),
            content_type="application/json",
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        )
        await exchange.publish(message, routing_key=routing_key)
        log.info("notify.published", routing_key=routing_key, title=alert.title)
    finally:
        await conn.close()
