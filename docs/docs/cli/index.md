---
title: Terminal client
---

# Terminal client

!!! note "Prototype"
    `ant` is an early prototype. Its commands, options and layout may change between releases.

`ant` is a small coding agent that runs in the terminal, built only on the public ant-ai API. You give it a task in plain words, such as "fix the failing test", and it reads the files of one folder, changes them and runs commands there, asking before every write or command; each step shows while it happens. It serves two purposes: a ready-to-use agent that reads, edits and runs code in a folder, and a client for any agent served over [ACP](../acp/index.md), with a full-screen view that follows the run.

It is also an example of the library at work. The agent is a plain [`Agent`][ant_ai.agent.agent.Agent] with the built-in file and shell tools and a planning tool; served with [`ACPServer`][ant_ai.acp.server.ACPServer], it asks for permission with `request_permission`; and the full-screen view reaches it only over ACP, as an editor would. Its source, in `ant_ai/cli`, shows how these pieces fit together.

```bash
uv add "ant-ai[cli]"
```

A first run, with a model and its key (see [Settings](#settings)):

```bash
export ANT_MODEL=anthropic/claude-sonnet-5-5 ANTHROPIC_API_KEY=...
cd my-project
ant --tui "explain what this project does"
```

The `cli` extra adds [Rich](https://github.com/Textualize/rich), [prompt_toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit) and [Textual](https://github.com/Textualize/textual).

## Settings

`ant` takes the model from `--model` or from the `ANT_MODEL` variable, with any name [LiteLLM](https://docs.litellm.ai/docs/providers) accepts. The variables can also live in `~/.ant/env`, one `KEY=value` per line; a variable already set in the environment wins over the file.

```bash
# ~/.ant/env (chmod 600: it can hold a key)
ANT_MODEL=anthropic/claude-sonnet-5-5
ANT_API_KEY=...
# ANT_API_BASE=http://localhost:8000/v1   for a vLLM server
```

Without `ANT_API_KEY`, LiteLLM reads the provider's own variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ...).

## Ways to run it

| Command                         | What it does                                                                        |
| ------------------------------- | ----------------------------------------------------------------------------------- |
| `ant`                           | Conversation in the terminal, the agent in the same process.                        |
| `ant "fix the failing test"`    | Runs one task and exits.                                                            |
| `ant --tui`                     | Full-screen view; the agent runs in its own process (`ant --serve`) and talks ACP. `ant --tui "task"` sends the task once the agent has started. |
| `ant --agent "python a.py"` | The same view over any ACP agent, e.g. one served with [`ACPServer`][ant_ai.acp.server.ACPServer]. |

`-C <dir>` sets the folder the agent works in (the current one by default), `--max-steps` the step limit of one turn, and `-c` continues the last conversation in that folder. `ant --serve` alone serves the agent over ACP on stdin/stdout, so an editor can use it like any other ACP agent; its tools work in the `-C` folder, whatever folder the editor sends.

## The agent

The agent is a plain [`Agent`][ant_ai.agent.agent.Agent] with a planning tool and six tools that work in the working folder:

| Tool          | What it does                                               | Asks first |
| ------------- | ---------------------------------------------------------- | :--------: |
| `list_dir`    | Lists a directory.                                         |            |
| `read_file`   | Reads a file, optionally a range of lines.                 |            |
| `search`      | Searches the files for a pattern.                          |            |
| `write_file`  | Writes a whole file.                                       |    yes     |
| `edit_file`   | Replaces one exact piece of text in a file.                |    yes     |
| `run_command` | Runs a shell command, starting in the folder.              |    yes     |

The file tools cannot reach outside the folder. A command only starts there: it runs with your own rights and can read or change any file you can, which is why `ant` asks first.

Before a write or a command, `ant` asks: **y** allows it once, **n** refuses it (the model receives the refusal as a tool error and continues from there), **a** allows every action of the same kind, writes or commands, for the rest of the session. `--yes` skips the questions.

Conversations are saved per folder under `~/.ant/sessions` (or `$ANT_HOME/sessions`), readable only by you, and the plan of each conversation next to them, not in the project; `/resume` or `-c` picks the last one up again. In the full-screen view the conversation lives in the agent process and is not saved.

## The full-screen view

`ant --tui` shows the conversation with each tool call folded on one line (its main argument, a short result and how long it took) and the model's reasoning, when it sends one, folded too. On a terminal of 120 columns or more, a column at the right follows the run:

| Part         | What it shows                                                                       |
| ------------ | ----------------------------------------------------------------------------------- |
| **Agents**   | The agent and the agents it called, each with its state.                            |
| **Plan**     | The checklist the agent writes with its planning tool; a long plan shows the items around the current one. |
| **Tools**    | The tools used in the conversation, how many times, and how many failed.            |
| **Messages** | Your messages, the answers, and the tasks and answers between agents, each with its time. `Enter` on a row shows it in full. |

The line under the conversation shows what the agent is doing, how full the model's context window is, the steps, the time and the tool calls. The context is the count the agent reports after each model call (ACP `usage_update`, which [`ACPServer`][ant_ai.acp.server.ACPServer] sends when the model reports its token usage and LiteLLM knows its window), with what arrived since, such as tool results, estimated on top; with an agent that reports nothing it is all estimated from the characters seen. On a narrower terminal the same parts are in a panel at the top, closed until you open it, and the plan is a block of the conversation. A permission question takes the place of the input.

| Key      | Action                       |
| -------- | ---------------------------- |
| `Esc`    | Stop the current turn; queued messages go back to the input. |
| `Ctrl+T` | Hide or show the column (or the panel on a narrow terminal). |
| `Ctrl+O` | Open or close all tool calls. |
| `Ctrl+L` | Start a new conversation; every panel starts empty. |
| `Ctrl+P` | Command palette.             |
| `Ctrl+Q` | Quit.                        |

A message sent while the agent starts or works waits and is sent when it is ready.

The view only speaks ACP, so it also works with an agent written by someone else, as long as that agent runs its own tools: the view offers it no file system and no terminal of the client. Some parts depend on what the agent sends: the plan appears only if it uses a planning tool, and the steps are counted from its tool calls.

## Limits of the prototype

- `/resume` and `-c` are not available in the full-screen view yet.
- A command stopped with `Esc` may keep running in the background.
- Tool results are not limited in size yet ([#198](https://github.com/idea-idsia/ant-ai/issues/198)): reading a very long file, listing a large folder or a command with a long output sends all of it to the model, which can fill its context or make a turn expensive. Run `ant` in a project folder, not in your home.
- The ant in the status line is drawn with Unicode 16 block characters; an older terminal or font may show empty boxes instead.
