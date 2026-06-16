"""agentkit — shared toolkit for self-hosted LangGraph agents.

Every agent in the fleet (helpdesk, monitoring, ...) is a *separate package*
but imports this toolkit to share one contract for:

- config      : env-driven settings layered on the shared infra (Postgres/Redis/LLM gateway)
- llm         : OpenAI-compatible chat client (-> external gateway) + Ollama embeddings, with cost metering
- observability: structlog JSON logging + optional Langfuse/OTel (kept lightweight)
- server      : FastAPI app factory with /healthz, /readyz, error handling
- auth        : HS256 JWT verification -> Principal (host issues tokens, agents never log in)
- db          : async psycopg pool + redis client (per-agent DB/schema on shared cluster)
- checkpoint  : LangGraph Postgres checkpointer built from settings

The fleet does NOT run a paid LangGraph Server. Each agent embeds the OSS
LangGraph library inside its own FastAPI/CLI process and plugs into a shared
infra layer (Postgres/Redis/RabbitMQ) you self-host.
"""

from agentkit.auth import Principal, verify_token
from agentkit.config import BaseAgentSettings
from agentkit.heartbeat import beat, create_heartbeat_table, last_beat
from agentkit.llm import LLMClient, Usage
from agentkit.metrics import MetricsRegistry, RollingCounter
from agentkit.notify import Alert, publish_alert
from agentkit.observability import get_logger, setup_observability
from agentkit.server import create_app

__all__ = [
    "BaseAgentSettings",
    "LLMClient",
    "Usage",
    "Principal",
    "verify_token",
    "create_app",
    "get_logger",
    "setup_observability",
    "Alert",
    "publish_alert",
    "MetricsRegistry",
    "RollingCounter",
    "create_heartbeat_table",
    "beat",
    "last_beat",
]

__version__ = "0.1.0"
