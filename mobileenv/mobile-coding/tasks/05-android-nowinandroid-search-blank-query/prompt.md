# Ignore blank and whitespace-padded search queries

This repository is Now in Android, an Android app written in Kotlin with Jetpack Compose. Its search feature lives
in the `feature/search` module, in `SearchViewModel` and `SearchScreen`
(package `com.google.samples.apps.nowinandroid.feature.search`).

Blank input is currently treated as a real search:

- `SearchViewModel.onSearchTriggered(query: String)` saves any query to the recent searches through
  `RecentSearchRepository.insertOrReplaceRecentSearch`, including `""` and queries made only of spaces.
- `SearchViewModel.searchResultUiState` treats a query as `SearchResultUiState.EmptyQuery` only when its raw length is
  below the minimum query length (2 characters), so `"   "` (three spaces) or `"   a"` start a real search.

Change the behaviour as follows:

1. `onSearchTriggered` does nothing for a blank query (empty or whitespace only): nothing is saved to the recent
   searches.
2. `searchResultUiState` compares the length of the query with surrounding whitespace removed against the minimum
   length, so `"   "` and `"   a"` both give `SearchResultUiState.EmptyQuery`, while `"ab"` still searches.
3. In `SearchScreen`'s search text field, pressing Enter or the keyboard's search action with a blank query must not
   trigger the search.

Non-blank queries keep their current behaviour, and the public API of `SearchViewModel` does not change.
