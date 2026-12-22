# Stop search results flickering to Loading on every query change

This repository is Now in Android, an Android app written in Kotlin with Jetpack Compose. Its search screen is driven
by `SearchViewModel.searchResultUiState: StateFlow<SearchResultUiState>` in the `feature/search` module (package
`com.google.samples.apps.nowinandroid.feature.search`).

Once the search index is ready, every change of the query (`onSearchQueryChanged(query: String)`) maps the results of
`GetSearchContentsUseCase` through `asResult()`, which emits a `Loading` value before each result. The UI therefore
switches to `SearchResultUiState.Loading` on every typed letter and the screen flickers.

Change `searchResultUiState` so that:

- after a query change, the state does not become `SearchResultUiState.Loading`; it keeps its previous value until
  the new results arrive, then becomes `SearchResultUiState.Success(topics, newsResources)` built from the use case's
  `UserSearchResult`;
- if the search flow fails with an exception, the state becomes `SearchResultUiState.LoadFailed` (still without an
  intermediate `Loading`);
- everything else is unchanged: the initial value stays `SearchResultUiState.Loading`, `SearchNotReady` while the
  search index is empty, and `EmptyQuery` for queries shorter than the minimum length.

Keep the public API of `SearchViewModel` and its constructor as they are.
