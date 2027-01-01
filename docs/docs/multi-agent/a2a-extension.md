---
title: A2A extension
---

# A2A extension

Every ant-ai A2A server declares this [A2A extension](https://a2a-protocol.org/latest/topics/extensions/) in its agent card:

| Field | Value |
|---|---|
| `uri` | `https://idea.idsia.ch/ant-ai/docs/multi-agent/a2a-extension/` |
| `required` | `false` |

The extension adds structured data to standard A2A objects; it changes no method and no message flow. A peer that does not know it ignores the metadata and still reads the answer from the text parts, as with any A2A agent.

Its metadata keys are prefixed with the URI, so they cannot clash with another extension's:

| Key | Holds |
|---|---|
| `https://idea.idsia.ch/ant-ai/docs/multi-agent/a2a-extension/event` | the ant-ai event |
| `https://idea.idsia.ch/ant-ai/docs/multi-agent/a2a-extension/compressionCheckpoint` | the compressed history |
| `https://idea.idsia.ch/ant-ai/docs/multi-agent/a2a-extension/contextUsage` | the tokens the model reported for the conversation |

Agents on ant-ai 1.15 and earlier used the bare keys `event` and `compressionCheckpoint`. Current agents still read them, so they can talk to older agents and rebuild conversations those stored; they write events under both the prefixed and the bare `event` key, so callers on those versions still see them, and checkpoints only under the prefixed key. Only agent messages are read for events and checkpoints: metadata a caller puts on its own messages is ignored.

## `…/event`

Messages, task status updates and artifact updates carry the ant-ai event they were made from under the `…/event` metadata key. The event is a JSON object whose `kind` field says which event it is:

| `kind` | Sent as | Meaning |
|---|---|---|
| `start` | status update (`working`) | The run started. |
| `update` | status update (`working`) | A workflow node started or finished. |
| `reasoning` | agent message | The model's reasoning, for models that expose it. Kept on the reply that follows it when the history is rebuilt. |
| `tool_calling` | agent message | The model called tools; `tool_calls` lists them. |
| `tool_result` | agent message | A tool returned. |
| `final_answer` | agent message | The answer. |
| `input_required` | agent message, task `input-required` | The agent asks the caller a question; the answer continues the same task. |
| `max_steps_reached` | agent message | The run hit its step limit. |
| `content_delta` | artifact update for the text of a reply, status update (`working`) for reasoning and tool-call arguments | A streamed chunk; `target_kind` says of what. |
| `completed` | status update (`completed`), an agent message when it has an `answer` | The run finished; `answer` is the workflow's final assistant message, when no `final_answer` already gave it. |

Every event also has `content`, `origin` (the workflow node, agent and step it came from), `metadata`, and, for streamed output, `stream_id`. The full schemas are the event classes in [`ant_ai.core.events`][ant_ai.core.events].

Streamed artifacts are named `<stream_id>:content` and hold only the text of replies. They are closed with an empty last chunk when the whole event is sent as a message.

## `…/compressionCheckpoint`

When history compression runs, the server stores the compressed conversation in a synthetic agent message with empty text, under the `…/compressionCheckpoint` metadata key: an object whose `messages` is a list of ant-ai messages, and whose `tasks` maps the id of each task the run started from to the id of the last message it saw of that task. The server reads it back to rebuild the history of later turns, which is that conversation, the messages after it, and the tasks the run did not see or that changed since; peers can ignore it. Agents on ant-ai 1.19 and earlier stored the list of messages itself, which is still read and replaces every earlier task.

## `…/contextUsage`

At the end of a run whose model reports its tokens, the server stores the count in the metadata of the task, under the `…/contextUsage` key, with the number and the size of the messages it covers and a SHA-256 hash of the name and system prompt of the agent. It lets the next turn know how full the context is before its first model call; peers can ignore it.
