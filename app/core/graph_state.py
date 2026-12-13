"""Read unfinished work without assuming snapshot.next includes failed tasks."""


def failed_nodes(snapshot) -> set[str]:
    return {task.name for task in snapshot.tasks if getattr(task, 'error', None) is not None}


def unfinished_nodes(snapshot) -> set[str]:
    # A task may already have pending resume writes. Some LangGraph versions
    # exclude it from next even though the task still has a persisted error.
    return set(snapshot.next) | failed_nodes(snapshot)
