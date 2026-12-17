from typing import ClassVar

from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.tools.tool import Tool


class HumanInputNeededTool(Tool):
    part_of_agent: ClassVar[bool] = True

    async def ask(self, question: str) -> ClarificationNeededOutput:
        return ClarificationNeededOutput(question=question)
