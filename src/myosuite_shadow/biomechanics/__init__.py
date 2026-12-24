"""Reusable model calculations for live estimates, independent of any study.

These modules build on the joint-coupling, landmark and fatigue code of MyoSuite:

- :mod:`.streaming_kinematics`: delayed kinematics of live pose streams.
- :mod:`.calibration`: participant strength, mass, anthropometry and fatigue fits.
- :mod:`.external_loads`: measured body/site wrenches and held-mass gravity loads.
- :mod:`.camera`: calibrated metric landmark reconstruction from camera images.
- :mod:`.observability`: degrees of freedom that a set of landmarks determines.
"""
