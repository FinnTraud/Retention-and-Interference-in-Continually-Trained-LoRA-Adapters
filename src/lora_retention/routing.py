"""Which adapter a fact or a question belongs to.

The experiments use an oracle router: the topic of each fact is known, so the
assignment is fixed and correct. This isolates the learning behaviour of the
adapters from routing errors, as agreed in the topic proposal. A learned
router (for example embedding similarity) can be added later with the same
interface and compared against the oracle.
"""

from __future__ import annotations


def adapter_name(topic: str) -> str:
    return f"topic_{topic}"


class OracleRouter:
    def route(self, topic: str) -> str:
        return adapter_name(topic)
