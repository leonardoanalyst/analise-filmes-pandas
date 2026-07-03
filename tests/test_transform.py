import pandas as pd
import pytest

from src.transform import (
    bayesian_average,
    build_movie_summary,
    clean_movies,
    clean_ratings,
    clean_title,
    explode_genres,
    extract_year,
    genre_stats,
    rating_count_by_decade,
    split_genres,
    to_decade,
)


def test_extract_year_finds_year_in_parentheses():
    assert extract_year("Toy Story (1995)") == 1995


def test_extract_year_returns_none_when_missing():
    assert extract_year("Untitled Project") is None


def test_clean_title_removes_year_suffix():
    assert clean_title("Toy Story (1995)") == "Toy Story"


def test_split_genres_splits_on_pipe():
    assert split_genres("Adventure|Animation|Comedy") == ["Adventure", "Animation", "Comedy"]


def test_split_genres_handles_no_genres_listed():
    assert split_genres("(no genres listed)") == []


def test_to_decade_rounds_down():
    assert to_decade(1995) == 1990
    assert to_decade(2004) == 2000
    assert to_decade(None) is None


@pytest.fixture
def movies_df():
    return pd.DataFrame(
        {
            "movieId": [1, 2, 3],
            "title": ["Toy Story (1995)", "Heat (1995)", "No Year Movie"],
            "genres": ["Adventure|Animation", "Action|Crime", "(no genres listed)"],
        }
    )


@pytest.fixture
def ratings_df():
    return pd.DataFrame(
        {
            "userId": [1, 2, 3, 1, 2],
            "movieId": [1, 1, 1, 2, 2],
            "rating": [5.0, 4.0, 3.0, 2.0, 2.0],
            "timestamp": [964982703, 964982704, 964982705, 964982706, 964982707],
        }
    )


def test_clean_movies_adds_year_decade_and_genre_list(movies_df):
    result = clean_movies(movies_df)

    assert result.loc[0, "title"] == "Toy Story"
    assert result.loc[0, "year"] == 1995
    assert result.loc[0, "decade"] == 1990
    assert result.loc[0, "genre_list"] == ["Adventure", "Animation"]
    assert pd.isna(result.loc[2, "year"])
    assert "genres" not in result.columns


def test_explode_genres_creates_one_row_per_genre(movies_df):
    exploded = explode_genres(clean_movies(movies_df))

    assert list(exploded["genre"]) == ["Adventure", "Animation", "Action", "Crime"]
    assert set(exploded["movieId"]) == {1, 2}


def test_clean_ratings_converts_timestamp_to_datetime(ratings_df):
    result = clean_ratings(ratings_df)

    assert "rated_at" in result.columns
    assert "timestamp" not in result.columns
    assert pd.api.types.is_datetime64_any_dtype(result["rated_at"])


def test_bayesian_average_pulls_toward_global_mean_with_few_votes():
    score = bayesian_average(mean_rating=5.0, num_ratings=1, global_mean=3.0, min_votes=10)
    assert 3.0 < score < 5.0
    assert score == pytest.approx((1 / 11) * 5.0 + (10 / 11) * 3.0)


def test_bayesian_average_approaches_mean_rating_with_many_votes():
    score = bayesian_average(mean_rating=4.5, num_ratings=10_000, global_mean=3.0, min_votes=10)
    assert score == pytest.approx(4.5, abs=0.01)


def test_build_movie_summary_aggregates_ratings_per_movie(movies_df, ratings_df):
    summary = build_movie_summary(clean_movies(movies_df), clean_ratings(ratings_df))

    movie_1 = summary.loc[summary["movieId"] == 1].iloc[0]
    assert movie_1["num_ratings"] == 3
    assert movie_1["avg_rating"] == pytest.approx(4.0)

    movie_3 = summary.loc[summary["movieId"] == 3].iloc[0]
    assert movie_3["num_ratings"] == 0 or pd.isna(movie_3["num_ratings"])


def test_genre_stats_counts_movies_per_genre(movies_df, ratings_df):
    clean = clean_movies(movies_df)
    summary = build_movie_summary(clean, clean_ratings(ratings_df))
    exploded = explode_genres(clean)

    stats = genre_stats(exploded, summary)

    assert stats.loc["Adventure", "num_movies"] == 1
    assert stats.loc["Action", "num_movies"] == 1


def test_rating_count_by_decade_groups_by_decade(movies_df, ratings_df):
    clean = clean_movies(movies_df)
    summary = build_movie_summary(clean, clean_ratings(ratings_df))

    result = rating_count_by_decade(summary)

    assert result.loc[1990, "num_movies"] == 2
