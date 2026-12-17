"""A small coding agent to run on benchmark tasks.

It knows nothing of sandboxes or benchmarks: `AntAgent` runs its tools in
each task's container.
"""

from ant_ai.agent import Agent
from ant_ai.llm.integrations.openai_llm import OpenAIChat
from ant_ai.tools.builtins import FilesystemTool, ShellTool

agent = Agent(
    name="coder",
    description="Solves coding tasks in its workspace.",
    system_prompt=(
        "You solve coding tasks on your own, in the current workspace. Look at "
        "the files you need, make the changes with your tools and check them by "
        "running commands. Nobody answers questions: finish the task, then say in "
        "one sentence what you did."
    ),
    llm=OpenAIChat("gpt-4.1-mini"),
    tools=[ShellTool(timeout=300), FilesystemTool()],
)
