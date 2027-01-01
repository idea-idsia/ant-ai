from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from typing import override

from a2a.server.agent_execution import (
    RequestContext,
    RequestContextBuilder,
)
from a2a.server.context import ServerCallContext
from a2a.server.id_generator import IDGenerator
from a2a.server.tasks import TaskStore
from a2a.types import ListTasksRequest, SendMessageRequest, Task, TaskState

from ant_ai.a2a.server.compression import Checkpoint, latest_checkpoint
from ant_ai.observer import obs

# States in which a task has stopped running, for now or for good.
_SETTLED: frozenset[TaskState] = frozenset(
    {
        TaskState.TASK_STATE_COMPLETED,
        TaskState.TASK_STATE_FAILED,
        TaskState.TASK_STATE_CANCELED,
        TaskState.TASK_STATE_REJECTED,
        TaskState.TASK_STATE_INPUT_REQUIRED,
        TaskState.TASK_STATE_AUTH_REQUIRED,
    }
)


class HistoryRequestContextBuilder(RequestContextBuilder):
    def __init__(
        self,
        should_populate_referred_tasks: bool = True,
        task_store: TaskStore | None = None,
        task_id_generator: IDGenerator | None = None,
        context_id_generator: IDGenerator | None = None,
    ) -> None:
        """Initializes the HistoryRequestContextBuilder.

        Args:
            should_populate_referred_tasks: If True (should always be True), the builder will fetch the
                earlier tasks of the message's context and the tasks referenced in
                `params.message.reference_task_ids`, and populate the
                `related_tasks` field in the RequestContext. Kept to match interface of SimpleRequestContextBuilder. Defaults to True.
            task_store: The TaskStore instance to use for fetching referred tasks.
                Required if `should_populate_referred_tasks` is True.
            task_id_generator: ID generator for new task IDs. Defaults to None.
            context_id_generator: ID generator for new context IDs. Defaults to None.
        """
        self._task_store: TaskStore | None = task_store
        self._should_populate_referred_tasks: bool = should_populate_referred_tasks
        self._task_id_generator: IDGenerator | None = task_id_generator
        self._context_id_generator: IDGenerator | None = context_id_generator

    @override
    async def build(
        self,
        context: ServerCallContext,
        params: SendMessageRequest | None = None,
        task_id: str | None = None,
        context_id: str | None = None,
        task: Task | None = None,
    ) -> RequestContext:
        """Builds the request context for an agent execution.
        This method assembles the RequestContext object.

        Args:
            params: The parameters of the incoming message send request.
            task_id: The ID of the task being executed.
            context_id: The ID of the current execution context.
            task: The primary task object associated with the request.
            context: The server call context, containing metadata about the call.

        Returns:
            An instance of RequestContext populated with the provided information
            and potentially a list of related tasks.
        """

        continued: Task | None = await self._continued_task(context, task, task_id)
        related_tasks: list[Task] | None = (
            await self._related_tasks(
                context, self._task_store, params, task_id, context_id, continued
            )
            if self._task_store and self._should_populate_referred_tasks
            else None
        )

        return RequestContext(
            call_context=context,
            request=params,
            task_id=task_id,
            context_id=context_id,
            task=task,
            related_tasks=related_tasks,
            task_id_generator=self._task_id_generator,
            context_id_generator=self._context_id_generator,
        )

    async def _continued_task(
        self, context: ServerCallContext, task: Task | None, task_id: str | None
    ) -> Task | None:
        """The task the message continues; some request handlers pass only its id."""
        if task is None and task_id and self._task_store:
            return await self._task_store.get(task_id, context=context)
        return task

    async def _related_tasks(
        self,
        context: ServerCallContext,
        task_store: TaskStore,
        params: SendMessageRequest | None,
        task_id: str | None,
        context_id: str | None,
        continued: Task | None,
    ) -> list[Task] | None:
        """The earlier tasks of the conversation and those referenced, in conversation
        order, without those a compression checkpoint among them sums up."""
        # A message that continues a task (one waiting on input) does not
        # reference the earlier turns itself: the task's own messages do.
        reference_ids: list[str] = (
            list(params.message.reference_task_ids) if params else []
        )
        # The task being continued is not related to itself.
        own: set[str] = {task_id} if task_id else set()
        if continued is not None:
            reference_ids += _referenced_ids(continued)
            own.add(continued.id)
        checkpoints: list[Checkpoint] = _checkpoints([continued] if continued else [])
        earlier: list[Task] = (
            await self.collect_context_tasks(
                context, task_store, context_id, exclude=own, checkpoints=checkpoints
            )
            if context_id
            else []
        )
        for item in earlier:
            reference_ids += _referenced_ids(item)
        referenced: list[Task] = (
            await self.collect_all_referenced_tasks(
                context,
                task_store,
                reference_ids,
                visited=own | {item.id for item in earlier},
                context_id=context_id,
            )
            if reference_ids
            else []
        )
        checkpoints += _checkpoints([*earlier, *referenced])
        related: list[Task] = _in_conversation_order(
            [*earlier, *referenced],
            [*(item.id for item in earlier), *reference_ids],
        )
        return [
            item for item in related if not any(cp.sums_up(item) for cp in checkpoints)
        ] or None

    async def collect_context_tasks(
        self,
        context: ServerCallContext,
        task_store: TaskStore,
        context_id: str,
        exclude: set[str],
        checkpoints: Sequence[Checkpoint] = (),
    ) -> list[Task]:
        """The earlier tasks of the conversation `context_id`, oldest first.

        Only tasks that stopped running count: a task still running in the same
        context has no settled history to share yet. The listing stops at the
        newest task a compression checkpoint sums up: the checkpoint's run started
        after that task's last update, so it also saw the tasks updated before.

        Args:
            context: The server call context; the store lists only its owner's tasks.
            task_store: The task store to list the tasks from.
            context_id: The conversation whose tasks are collected.
            exclude: Task IDs to leave out, such as the task of the request itself.
            checkpoints: Compression checkpoints of the conversation known already,
                in addition to those of the listed tasks.

        Returns:
            The tasks, in the order they were last updated, oldest first.
        """
        newest_first: list[Task] = []
        known: list[Checkpoint] = list(checkpoints)
        page_token: str = ""
        while True:
            page = await task_store.list(
                ListTasksRequest(context_id=context_id, page_token=page_token),
                context,
            )
            for item in page.tasks:
                if item.id in exclude or item.status.state not in _SETTLED:
                    continue
                if any(cp.sums_up(item) for cp in known):
                    return newest_first[::-1]
                newest_first.append(item)
                if (cp := latest_checkpoint(item)) is None:
                    continue
                if cp.tasks is None:
                    return newest_first[::-1]
                known.append(cp)
            if not page.next_page_token:
                return newest_first[::-1]
            page_token = page.next_page_token

    async def collect_all_referenced_tasks(
        self,
        context: ServerCallContext,
        task_store: TaskStore,
        initial_ids: Sequence[str],
        visited: set[str] | None = None,
        context_id: str | None = None,
    ) -> list[Task]:
        """
        Recursively collects all tasks referenced by the given list of task IDs.
        This method performs a breadth-first search through the task graph, starting from the initial task IDs,
        and collects all tasks that are directly or indirectly referenced.

        Args:
            context: The server call context containing user information and other relevant
            task_store: The task store to retrieve tasks from given their IDs.
            initial_ids: The list of initial task IDs to start the search from.
            visited: A set of task IDs that have already been visited during the search to avoid cycles.
                This is used internally during the recursion and should not be provided by the caller.
            context_id: The conversation of the request. Its own tasks are left out:
                they come from `collect_context_tasks`, which knows which of them count.

        Returns:
            A list of Task objects that are referenced by the initial task IDs, including the tasks corresponding to the initial IDs themselves.
            Each task comes after the tasks it references; tasks that no reference orders keep the order of `initial_ids`.
        """

        visited: set[str] = set() if visited is None else visited

        tasks: list[Task] = []
        queue: list[str] = [tid for tid in initial_ids if tid not in visited]

        while queue:
            found: list[Task] = await _fetch_tasks(
                context, task_store, list(dict.fromkeys(queue))
            )
            queue: list[str] = []
            for item in found:
                if item.id in visited:
                    continue
                visited.add(item.id)
                if context_id and item.context_id == context_id:
                    continue
                tasks.append(item)
                queue.extend(_referenced_ids(item))

            queue: list[str] = [tid for tid in queue if tid not in visited]

        return _in_conversation_order(tasks, initial_ids)


async def _fetch_tasks(
    context: ServerCallContext, task_store: TaskStore, task_ids: list[str]
) -> list[Task]:
    """The stored tasks among `task_ids`, in order; the missing ones are reported."""
    results: list[Task | None] = await asyncio.gather(
        *(task_store.get(tid, context=context) for tid in task_ids),
    )
    found: list[Task] = []
    for tid, item in zip(task_ids, results, strict=True):
        if isinstance(item, Task):
            found.append(item)
        else:
            await obs.event("a2a.referenced_task.unresolved", task_id=tid)
    return found


def _checkpoints(tasks: list[Task]) -> list[Checkpoint]:
    return [cp for task in tasks if (cp := latest_checkpoint(task)) is not None]


def _referenced_ids(task: Task) -> list[str]:
    return [tid for msg in task.history or () for tid in msg.reference_task_ids or ()]


def _in_conversation_order(tasks: list[Task], initial_ids: Sequence[str]) -> list[Task]:
    """`tasks` ordered so that each one comes after every task it references.

    A message can only reference a task that already exists, so this is the order of
    the conversation, whether each turn references the turn before it or every
    earlier turn. Ties go to `initial_ids` order, then to the order of collection.
    """
    by_id: dict[str, Task] = {task.id: task for task in tasks}
    rank: dict[str, int] = {}
    for tid in [*initial_ids, *by_id]:
        if tid in by_id:
            rank.setdefault(tid, len(rank))

    def references(tid: str) -> Iterator[str]:
        refs: set[str] = {r for r in _referenced_ids(by_id[tid]) if r in by_id}
        return iter(sorted(refs, key=rank.__getitem__))

    ordered: list[Task] = []
    placed: set[str] = set()
    for root in sorted(rank, key=rank.__getitem__):
        if root in placed:
            continue
        placed.add(root)
        stack: list[tuple[str, Iterator[str]]] = [(root, references(root))]
        while stack:
            tid, refs = stack[-1]
            ref: str | None = next((r for r in refs if r not in placed), None)
            if ref is None:
                stack.pop()
                ordered.append(by_id[tid])
            else:
                placed.add(ref)
                stack.append((ref, references(ref)))
    return ordered
