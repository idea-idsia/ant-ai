---
title: Multi-agent
---

# Multi-agent setup

A [`Colony`][ant_ai.a2a.colony.Colony] connects multiple agents over the [A2A protocol](https://a2a-protocol.org/), so they can delegate tasks to each other at runtime. Each agent in the colony runs as its own ASGI service and is reachable by the others as a tool.

## Core concepts

| Concept                | Description                                                                            |
| ---------------------- | -------------------------------------------------------------------------------------- |
| **Agent**              | An LLM actor with tools and a workflow (see [Single-agent](../single-agent/index.md)). |
| **AgentCard**          | A2A metadata: the agent's URL, skills, and capabilities.                               |
| **Colony**             | Registry that wires agents together and produces ASGI apps for deployment.             |
| **Collaboration edge** | A directed link allowing one agent to call another as a tool.                          |

## Registering agents

Create a `Colony` and register each agent with `colony.agent()`. Every agent needs an `AgentCard` that declares its URL and skills.

```python
from a2a.types import AgentCard, AgentCapabilities, AgentInterface, AgentSkill
from ant_ai.a2a import Colony

colony = Colony(db_url="postgresql+asyncpg://user:pass@host/db")

card = AgentCard(
        name="codegen",
        description="Writes Python code.",
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=True),
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url="http://codegen-agent:9001/")],
        skills=[AgentSkill(id="develop", name="Write python code", ...)],
    )

colony.agent(
    "codegen",
    agent=codegen_agent,
    workflow=codegen_workflow,
    card=card,
)
```

If you don't need a persistent task store, omit `db_url` and the colony will use an in-memory store.

## Setting up collaborations

`colony.collab(source, target)` adds the target agent as a callable tool on the source agent. The source can then invoke the target during its ReAct loop, exactly like any other tool.

```python
colony.collab("codegen", "testgen")  # codegen can call testgen
colony.collab("quality", "codegen")  # quality can call codegen

# bidirectional shorthand
colony.collab("codegen", "quality", mutual=True)
```

Under the hood this creates an [`A2AAgentTool`][ant_ai.a2a.client.tool.A2AAgentTool] configured with the target's URL (from `AgentCard.supported_interfaces[0].url`), and attaches it to the source agent.

## Deploying agents

`colony.asgi(agent_name=...)` returns a FastAPI (or Starlette) ASGI application for the named agent, ready to be served with any ASGI server. It serves the agent card at `/.well-known/agent-card.json` and both A2A bindings: JSON-RPC at `/` and HTTP+JSON (`/message:send`, `/tasks/{id}`, …). List each binding the agent should be reached through in the card's `supported_interfaces`.

```python
import uvicorn

asgi_app = colony.asgi(agent_name="codegen", use_fastapi=True)
_, port = colony.get_agent_host("codegen")
uvicorn.run(asgi_app, host="0.0.0.0", port=port)
```

Each agent is a separate process. Run them independently (e.g. one container each):

```bash
python -m myapp start codegen   # listens on port 9001
python -m myapp start testgen   # listens on port 9002
python -m myapp start quality   # listens on port 9003
```

The `Colony` object must be constructed identically in every process so that each agent knows the full collaboration graph and can route calls correctly.

To run the tools of an agent in a container of its own for each conversation, pass `sandbox=` to `colony.agent()`; see [Serving agents](../single-agent/sandbox.md#serving-agents).

## Authentication

Authentication is off unless you turn it on. To turn it on, give the server a standard Starlette [`AuthenticationBackend`](https://www.starlette.io/authentication/), declare the scheme on the agent card, and give the callers an a2a-sdk `a2a.client.auth.CredentialService` that supplies the token.

```python
import os

from a2a.client.auth import CredentialService
from ant_ai.a2a import A2AConfig
from a2a.types import HTTPAuthSecurityScheme, SecurityRequirement, SecurityScheme
from starlette.authentication import AuthCredentials, AuthenticationBackend, SimpleUser


class TokenBackend(AuthenticationBackend):
    async def authenticate(self, conn):
        token = conn.headers.get("Authorization", "").removeprefix("Bearer ")
        user = lookup_user(token)  # your token check
        return (AuthCredentials(["authenticated"]), SimpleUser(user)) if user else None


class Token(CredentialService):
    async def get_credentials(self, security_scheme_name, context):
        return os.environ["CODEGEN_TOKEN"]


card.security_schemes["bearer"].CopyFrom(
    SecurityScheme(http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer"))
)
card.security_requirements.append(SecurityRequirement(schemes={"bearer": {}}))

colony.agent(
    "codegen",
    agent=codegen_agent,
    workflow=codegen_workflow,
    card=card,
    auth=TokenBackend(),
)
colony.collab(
    "quality",
    "codegen",
    config=A2AConfig(endpoint="http://codegen-agent:9001/", credentials=Token()),
)
```

With `A2AServer` directly, pass `auth=TokenBackend()` to the server, and on the client pass `credentials` in `A2AConfig`.

With `auth` set:

- the agent card stays public, and calls the backend does not authenticate get `401`;
- `InvocationContext.user_id` still comes from the request metadata: authenticated callers are trusted to say which user they act for, so a colony agent can forward its end user;
- the task store keeps each user's tasks apart, so one caller cannot load another caller's tasks by id.

On the client, the credential goes in the header that the card's scheme names: `Authorization: Bearer …` for HTTP bearer, OAuth2 and OpenID Connect, and the named header for an API key.

## AgentCard URL convention

Use DNS names that resolve inside your deployment environment (Docker Compose service names, Kubernetes service names, etc.):

```
http://codegen-agent:9001/
http://testgen-agent:9002/
http://quality-agent:9003/
```

## End-to-end request flow

1. An external client sends a request to one agent (the _entry point_).
2. The receiving agent's `Workflow` runs; nodes invoke the `Agent` via `agent.stream()`.
3. When the agent decides to call a collaborator, it issues an `A2AAgentTool` call, which makes an HTTP request to the target agent's A2A endpoint.
4. The target agent runs its own workflow, streams events back, and returns a final answer.
5. The source agent incorporates the result as a tool result and continues its ReAct loop.

If the target agent [asks for clarification](../single-agent/index.md#asking-the-user-for-input), its task stays `input-required` and the call fails with the question, as for a local subagent: the source agent's model answers it from what it knows, or asks the user itself. The next call to the same collaborator in that session continues the waiting task (it sends the task's `task_id`, as A2A specifies), so the target agent resumes with its own history and reads the new message as the answer.

The target agent rebuilds each request's history from its conversation, the A2A `contextId`: the earlier tasks of that context that are no longer running, oldest first, plus any tasks the message names in `referenceTaskIds`. `A2AAgentTool` sends the caller's session as the `contextId`, so a collaborator remembers the earlier calls of the same session. To start a separate conversation, or a branch of one, send a new `contextId` and reference the tasks it should build on.

Agents exchange their events (tool calls, results, answers, questions) as metadata defined by the [ant-ai A2A extension](a2a-extension.md), which every ant-ai server declares in its card.

See [Architecture](../architecture/index.md) for the full event-streaming sequence diagram, and [Streaming](../single-agent/streaming.md#over-a2a) for how live token deltas are forwarded (or not) between agents in a colony.

## Full example

See the [Multi-agent example](example.md) for a complete software-engineering colony with three collaborating agents.
