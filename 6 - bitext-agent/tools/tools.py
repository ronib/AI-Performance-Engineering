def filter_by_category(df, category):
    return df[df["category"] == category]


def filter_by_intent(df, intent):
    return df[df["intent"] == intent]


def count_rows(df):
    return len(df)


def sample_rows(df, n=5):
    return df.sample(n)