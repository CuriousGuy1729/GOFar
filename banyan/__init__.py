"""BANYAN — many roots, one mind.

MVP 1 implementation of the design in DESIGN.md:
workers contribute (simulated) GPU capacity, a coordinator assembles
pipeline/MoE clusters across them, metering converts work into BCUs,
verification spot-checks it, and a hash-chained ledger settles points.
"""

__version__ = "0.1.0"
