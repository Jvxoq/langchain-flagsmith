"""Control a LangChain agent's model, prompt, tools and kill switch from Flagsmith flags."""

from langchain_flagsmith.core import AgentFlags, Catalog, Fixed, Open, RunConfig
from langchain_flagsmith.errors import package_version

__version__ = package_version()

__all__ = ["AgentFlags", "Catalog", "Fixed", "Open", "RunConfig", "__version__"]
