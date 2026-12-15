from .base import PFLClient  # noqa: F401
from .ditto import DittoClient
from .fedper import FedPerClient
from .fine_tuning import FineTuningClient

CLIENTS = {"fine_tuning": FineTuningClient, "ditto": DittoClient, "fedper": FedPerClient}
