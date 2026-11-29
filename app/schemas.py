from pydantic import BaseModel


class ClusterLabelResult(BaseModel):
    status: str
    points_read: int
    points_clustered: int
    clusters_found: int
    noise_points: int
    points_updated: int
    # Topics given a new name by a model call, and topics that kept the
    # previous run's name by member overlap (ADR-0007).
    named: int = 0
    reused: int = 0
