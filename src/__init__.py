"""Football Tactical Intelligence Platform source package.

This package contains all production source code for the platform, organized
as a layered architecture:

* ``config``        - configuration loading & validation (Pydantic Settings)
* ``core``           - abstract interfaces (ports) for the domain
* ``schemas``        - Pydantic data models shared across layers
* ``exceptions``     - centralized exception hierarchy
* ``utils``          - stateless, dependency-free utility functions
* ``services``       - application services orchestrating use cases
* ``repositories``   - data access abstractions
* ``api``            - FastAPI presentation layer
* ``dashboard``      - Streamlit presentation layer
* ``detection`` / ``tracking`` / ``formation`` / ``homography`` /
  ``visualization`` / ``analytics`` - domain modules implemented in later
  phases of the project.
"""

__version__ = "0.1.0"
