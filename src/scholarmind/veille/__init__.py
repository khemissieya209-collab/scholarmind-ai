"""Automated Tech-Watch (Veille Technologique) & n8n integration subsystem."""

from scholarmind.veille.tech_watch import TechWatchDigest, list_digests, run_tech_watch

__all__ = ["TechWatchDigest", "list_digests", "run_tech_watch"]
