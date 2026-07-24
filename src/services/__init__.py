"""Application services: orchestrate use cases across domain modules.

Services compose the abstract interfaces in ``src.core.interfaces`` (once
concrete adapters exist) into complete use cases, e.g. "process an uploaded
video end-to-end and produce a Match + MatchAnalytics". The API and
dashboard layers depend on services, never on domain modules directly, so
that presentation logic stays decoupled from orchestration logic.

Not implemented in this phase by design - this phase establishes the
directory and its role in the layered architecture only.
"""
