import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RoutingEvent:
    timestamp: float
    event: str
    details: dict[str, Any] = field(default_factory=dict)


class RoutingMetrics:
    def __init__(self, max_events: int = 200) -> None:
        self._counters: Counter[str] = Counter()
        self._events: deque[RoutingEvent] = deque(maxlen=max_events)

    def increment(self, name: str, amount: int = 1) -> None:
        self._counters[name] += amount

    def record(self, event: str, **details: Any) -> None:
        self.increment(f"events.{event}")
        self._events.append(
            RoutingEvent(
                timestamp=time.time(),
                event=event,
                details=details,
            )
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "counters": dict(self._counters),
            "events": [
                {
                    "timestamp": event.timestamp,
                    "event": event.event,
                    "details": event.details,
                }
                for event in self._events
            ],
        }
