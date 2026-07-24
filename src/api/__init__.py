"""FastAPI presentation layer.

Contains the application factory (:mod:`src.api.app`), dependency providers
(:mod:`src.api.dependencies`), custom middleware (:mod:`src.api.middleware`),
and versioned routers (:mod:`src.api.routers`). This layer must not contain
business logic - it delegates to :mod:`src.services` (added in a later
phase) for anything beyond request/response wiring.
"""
