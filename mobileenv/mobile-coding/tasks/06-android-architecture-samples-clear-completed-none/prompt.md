# Tell the user when "Clear completed" has nothing to clear

This repository is Android Architecture Samples, a to-do app in Kotlin with Jetpack Compose (module `app`, package
`com.example.android.architecture.blueprints.todoapp`). On the task list, the overflow menu's "Clear completed"
action calls `TasksViewModel.clearCompletedTasks()`, which clears the completed tasks through `TaskRepository`,
sets the snackbar message `R.string.completed_tasks_cleared` ("Completed tasks cleared") in
`TasksUiState.userMessage`, and refreshes.

The message is misleading when there is nothing to clear. Change `clearCompletedTasks()` so that:

- when the repository holds no completed task (including when it holds no task at all), it does not clear or
  refresh anything and sets `userMessage` to the existing string resource `R.string.no_tasks_completed`
  ("You have no completed TO-DOs!"); the task list is unchanged;
- when there is at least one completed task, it behaves exactly as today (completed tasks removed, active tasks kept,
  `userMessage` set to `R.string.completed_tasks_cleared`).

Read the tasks through the existing `TaskRepository` API; do not change the repository interface, the UI state
classes or the string resources.
