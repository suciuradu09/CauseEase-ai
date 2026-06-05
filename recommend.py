from collaborative_user import recommend_user_based


def recommend_events(user_event_matrix, event_metadata_df, user_id, num_recommendations=5):
    interactions_df = user_event_matrix.stack().reset_index(name="interaction_value")
    if "user_id" not in interactions_df.columns:
        interactions_df = interactions_df.rename(columns={interactions_df.columns[0]: "user_id"})
    if "event_id" not in interactions_df.columns:
        interactions_df = interactions_df.rename(columns={interactions_df.columns[1]: "event_id"})

    metadata = event_metadata_df.reset_index()
    if "event_id" not in metadata.columns:
        metadata = metadata.rename(columns={metadata.columns[0]: "event_id"})

    recommendations = recommend_user_based(
        str(user_id),
        user_event_matrix,
        interactions_df,
        metadata,
        "cosine",
        num_recommendations,
    )
    return [item["eventId"] for item in recommendations]
