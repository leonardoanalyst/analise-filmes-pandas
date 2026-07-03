"""Funções de limpeza, transformação e modelagem para o dataset MovieLens."""

import re

import pandas as pd

YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


def extract_year(title: str) -> int | None:
    match = YEAR_PATTERN.search(title)
    return int(match.group(1)) if match else None


def clean_title(title: str) -> str:
    return YEAR_PATTERN.sub("", title).strip()


def split_genres(genres: str) -> list[str]:
    if genres == "(no genres listed)":
        return []
    return genres.split("|")


def to_decade(year: float | None) -> float | None:
    return (year // 10) * 10 if pd.notna(year) else None


def clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    result = movies.copy()
    result["year"] = result["title"].apply(extract_year)
    result["decade"] = result["year"].apply(to_decade)
    result["title"] = result["title"].apply(clean_title)
    result["genre_list"] = result["genres"].apply(split_genres)
    return result.drop(columns=["genres"])


def explode_genres(clean_movies_df: pd.DataFrame) -> pd.DataFrame:
    exploded = clean_movies_df[["movieId", "genre_list"]].explode("genre_list")
    exploded = exploded.rename(columns={"genre_list": "genre"}).dropna(subset=["genre"])
    return exploded.reset_index(drop=True)


def clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    result = ratings.copy()
    result["rated_at"] = pd.to_datetime(result["timestamp"], unit="s")
    return result.drop(columns=["timestamp"])


def bayesian_average(
    mean_rating: float, num_ratings: int, global_mean: float, min_votes: int
) -> float:
    return (num_ratings / (num_ratings + min_votes)) * mean_rating + (
        min_votes / (num_ratings + min_votes)
    ) * global_mean


def build_movie_summary(
    clean_movies_df: pd.DataFrame, clean_ratings_df: pd.DataFrame, min_votes: int = 10
) -> pd.DataFrame:
    stats = clean_ratings_df.groupby("movieId")["rating"].agg(["mean", "count"])
    stats = stats.rename(columns={"mean": "avg_rating", "count": "num_ratings"})

    global_mean = clean_ratings_df["rating"].mean()
    stats["bayesian_score"] = stats.apply(
        lambda row: bayesian_average(
            row["avg_rating"], row["num_ratings"], global_mean, min_votes
        ),
        axis=1,
    )

    summary = clean_movies_df.merge(stats, on="movieId", how="left")
    return summary


def genre_stats(exploded_genres_df: pd.DataFrame, movie_summary_df: pd.DataFrame) -> pd.DataFrame:
    merged = exploded_genres_df.merge(
        movie_summary_df[["movieId", "avg_rating", "num_ratings"]], on="movieId", how="left"
    )
    stats = merged.groupby("genre").agg(
        num_movies=("movieId", "nunique"),
        avg_rating=("avg_rating", "mean"),
        total_ratings=("num_ratings", "sum"),
    )
    return stats.sort_values("num_movies", ascending=False)


def rating_count_by_decade(movie_summary_df: pd.DataFrame) -> pd.DataFrame:
    valid = movie_summary_df.dropna(subset=["decade"])
    stats = valid.groupby("decade").agg(
        num_movies=("movieId", "nunique"),
        avg_rating=("avg_rating", "mean"),
    )
    return stats.sort_index()
